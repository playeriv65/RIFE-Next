"""Practical-RIFE v4.25 flow network with its training-only branches (teacher, time predictor).

Ported from the author's training repo (RIFE4.25/Flownet.py). The inference graph is the released
IFNet_HDv3; `widths` selects the variant (4.25: last block 32, 4.25.lite: last block 24).
"""

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from model.flow_correction import FlowCorrection
from model.warplayer import (
    bspline9_coefficients,
    gaussian_blur,
    warp,
    warp_bspline,
    warp_catmull_rom,
    warp_half_resolution,
)


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.LeakyReLU(0.2, True),
    )


LUMA_BGR = (0.0722, 0.7152, 0.2126)  # BT.709, in the channel order of the training frames


def luma(x):
    """Y plane [B, 1, H, W] of BGR frames [B, 3, H, W]."""
    b, g, r = x.split(1, 1)
    return LUMA_BGR[0] * b + LUMA_BGR[1] * g + LUMA_BGR[2] * r


def area_resize(x, size):
    """Anti-aliased downsample of [B, C, H, W] to `size`: box average when the factor is the same integer on both axes
    (`avg_pool2d`), else bilinear with `antialias=True`. A target at least as large as the input is plain bilinear."""
    h, w = x.shape[-2:]
    if (h, w) == tuple(size):
        return x
    if h % size[0] == 0 and w % size[1] == 0 and h // size[0] == w // size[1]:
        return F.avg_pool2d(x, h // size[0])
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False, antialias=True)


class Encoder(nn.Module):
    """Per-image feature encoder (4 channels at full resolution, or with `feature_stride` = 2 at half resolution). With
    `luma_input` it reads only the Y plane of the BGR frame it is given."""

    def __init__(self, luma_input=False, feature_stride=1):
        super().__init__()
        if feature_stride not in (1, 2):
            raise ValueError(f'feature_stride must be 1 or 2, not {feature_stride}')
        self.luma_input = luma_input
        self.cnn0 = nn.Conv2d(1 if luma_input else 3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = (
            nn.ConvTranspose2d(16, 4, 4, 2, 1) if feature_stride == 1 else nn.Conv2d(16, 4, 3, 1, 1)
        )
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x, feat=False):
        x0 = self.cnn0(luma(x) if self.luma_input else x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        x3 = self.cnn3(x)
        if feat:
            return [x0, x1, x2, x3]
        return x3


class ResConv(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class ImageStem(nn.Module):
    """First convolution of a full-resolution block, stride 2, that reads only its first `full` channels (the warped images) at full
    resolution. The other inputs are smooth maps (features and earlier outputs, computed at 1/2 resolution or less): a 1x1 convolution
    takes them at every second pixel."""

    def __init__(self, in_planes, out_planes, full):
        super().__init__()
        self.channels = full
        self.images = nn.Conv2d(full, out_planes, 3, 2, 1)
        self.maps = nn.Conv2d(in_planes - full, out_planes, 1, bias=False)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        n = self.channels
        return self.relu(self.images(x[:, :n]) + self.maps(x[:, n:, ::2, ::2]))


# Maps of one further sample per frame: offsets of the two flows (4, in pixels of the block's grid) and one logit per frame.
SAMPLE_MAPS = 6


class IFBlock(nn.Module):
    """One refinement block: flow (4), mask (1) and confidence/feature (8) maps. With `samples` > 1 also `SAMPLE_MAPS` maps for every
    further sample per frame of its blended output (`blend_samples`), from a second output convolution that starts at zero.
    The maps come out at the resolution of the block's input, or with `output_stride` = 4 at that of its ResConv layers, from a plain
    3x3 convolution; `forward` enlarges them bilinearly to the frame in both cases. `stem_channels`: see `ImageStem`; None = an ordinary
    first convolution."""

    def __init__(
        self,
        in_planes,
        c=64,
        depth=8,
        dilations=None,
        samples=1,
        output_stride=1,
        stem_channels=None,
    ):
        super().__init__()
        dilations = (1,) * depth if dilations is None else tuple(dilations)
        if len(dilations) != depth:
            raise ValueError(f'{len(dilations)} dilations for {depth} ResConv layers')
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1)
            if stem_channels is None
            else ImageStem(in_planes, c // 2, stem_channels),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(*[ResConv(c, d) for d in dilations])
        if output_stride not in (1, 4) or (output_stride > 1 and samples > 1):
            raise ValueError(f'no output stride {output_stride} with {samples} samples per frame')
        self.output_stride = output_stride
        if output_stride == 4:
            self.lastconv = nn.Sequential(nn.Conv2d(c, 13, 3, 1, 1))
        else:
            self.lastconv = nn.Sequential(
                nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2)
            )
        self.sampleconv = None
        if samples > 1:
            maps = SAMPLE_MAPS * (samples - 1)
            self.sampleconv = nn.Sequential(
                nn.ConvTranspose2d(c, 4 * maps, 4, 2, 1), nn.PixelShuffle(2)
            )
            nn.init.zeros_(self.sampleconv[0].weight)
            nn.init.zeros_(self.sampleconv[0].bias)

    def decode(self, x):
        x = self.convblock(self.conv0(x))
        if self.sampleconv is None:
            return self.lastconv(x)
        return torch.cat((self.lastconv(x), self.sampleconv(x)), 1)

    def forward(self, x, flow, scale=1, area=False):
        """`area`: downsample the inputs (images, features, mask, flow) by averaging instead of bilinear point samples."""
        if area:
            size = (int(x.shape[2] / scale), int(x.shape[3] / scale))
            x = area_resize(x, size)
        else:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode='bilinear', align_corners=False)
        if flow is not None:
            if area:
                flow = area_resize(flow, size) / scale
            else:
                flow = (
                    F.interpolate(
                        flow, scale_factor=1.0 / scale, mode='bilinear', align_corners=False
                    )
                    * 1.0
                    / scale
                )
            x = torch.cat((x, flow), 1)
        tmp = self.decode(x)
        tmp = F.interpolate(
            tmp, scale_factor=scale * self.output_stride, mode='bilinear', align_corners=False
        )
        flow = tmp[:, :4] * scale
        mask = tmp[:, 4:5]
        conf = tmp[:, 5:]
        return flow, mask, conf


class FlowNetOutput(NamedTuple):
    flow_list: list
    mask: torch.Tensor  # sigmoid mask of the last block
    merged: list  # per-block blended frames
    teacher_merged: list  # [confidence-weighted teacher, gt-guided teacher]; [] without gt
    flow_teacher: list  # [confidence-weighted teacher flow]; [] without gt
    loss_cons: torch.Tensor  # flow consistency to both teachers
    loss_time: torch.Tensor  # time predictor loss


EPE_EPS = (
    1e-6  # added under the square root of the squared flow error: d sqrt(x) / dx is infinite at 0
)


def make_caltime():
    """Time predictor: cat(img0, img1, gt, f0, f1) at full resolution -> one scalar per sample."""
    return nn.Sequential(
        nn.Conv2d(9 + 2 * 4, 32, 3, 2, 1),
        nn.LeakyReLU(0.2, True),
        nn.Conv2d(32, 64, 3, 2, 1),
        nn.LeakyReLU(0.2, True),
        nn.Conv2d(64, 64, 3, 1, 1),
        nn.LeakyReLU(0.2, True),
        nn.Conv2d(64, 64, 3, 1, 1),
        nn.LeakyReLU(0.2, True),
        nn.Conv2d(64, 1, 3, 1, 1),
        nn.Sigmoid(),
    )


# Input channels of the gt-guided teacher block: warped img0 / img1 / gt, two warped feature maps, timestep, mask, 8 feat, and the 4 flow
# channels the block concatenates itself.
TEACHER_IN_PLANES = 9 + 2 * 4 + 1 + 1 + 8 + 4


class FrameMaps(NamedTuple):
    """What `finish_cascade` needs when the output frames are not simply the frames at the network's own flows: the network saw a
    reduced picture of the frames, or its flows are corrected before the output."""

    flows: list  # per block, the network's flow for the frame's grid, in its pixels
    masks: list  # per block, the blend weight (sigmoid) on the frame's grid
    teacher_images: (
        torch.Tensor | None
    )  # with gt: both images at the last flow and gt, as the network's picture has them
    enlarge_flow: Callable  # from the network's picture to the frame
    enlarge: Callable  # the same for other maps


def timestep_maps(x, timestep):
    """Timestep as a map [B, 1, H, W]: a float is constant, a tensor [B, 1, 1, 1] is per sample."""
    if not torch.is_tensor(timestep):
        return (x[:, :1].clone() * 0 + 1) * timestep
    return timestep.repeat(1, 1, x.shape[2], x.shape[3])


def predict_time(caltime, x, f0, f1):
    return caltime(torch.cat((x, f0, f1), 1)).mean(3, True).mean(2, True)


def finish_cascade(
    teacher,
    cons_weight,
    warp_fn,
    source0,
    source1,
    gt,
    timestep,
    timestep_label,
    pred_time,
    flow_list,
    mask_list,
    feat_list,
    warped,
    warped_feats,
    last_feat,
    blended,
    frame=None,
):
    """Everything after the student blocks (author's Flownet.py): confidence-weighted teacher, gt-guided teacher block, per-block
    blended frames, flow consistency and time predictor losses.

    `flow_list[i]` = accumulated flow after block i, `mask_list[i]` its mask logits, `feat_list[i]`
    its first feat channel, all at full resolution; `warped[i]` = (img0, img1) sampled for the output
    with block i's flow; `warp_fn(source0, flow)` does the same for the teachers, `source0` / `source1` being the frames as it
    reads them (the frames themselves, or their B-spline coefficients); `warped_feats` = (f0, f1) warped by the last flow at
    full resolution; `last_feat` = the last block's 8 feat channels; `blended[i]` replaces the blend of `warped[i]` as block i's output
    frame unless it is None. Without gt (inference, `gt.shape[1] == 0`) only the blended frames form.
    With `frame` (`FrameMaps`) the network's maps belong to its picture, everything that is sampled or compared (`gt`, `warped`, the
    sources) to the frame.
    """
    has_gt = gt.shape[1] == 3
    same = lambda maps: maps
    enlarge_flow, enlarge = (same, same) if frame is None else (frame.enlarge_flow, frame.enlarge)
    n = len(flow_list)
    flow_list_teacher = []
    teacher_list = []
    conf = torch.clamp(torch.cat(feat_list, 1), 0.1, 1)
    conf = conf / (conf.sum(1, True) + 1e-3)
    if has_gt:
        flow = flow_list[-1]
        mask = mask_list[-1]
        teacher_images = (*warped[-1], gt) if frame is None else (frame.teacher_images,)
        warped_f0, warped_f1 = warped_feats
        flow_teacher = 0
        mask_teacher = 0
        for i in range(n):
            flow_teacher += conf[:, i : i + 1] * flow_list[i]
            mask_teacher += conf[:, i : i + 1] * mask_list[i]
        flow_teacher = enlarge_flow(flow_teacher)
        warped_img0_teacher = warp_fn(source0, flow_teacher[:, :2])
        warped_img1_teacher = warp_fn(source1, flow_teacher[:, 2:4])
        mask_teacher = enlarge(torch.sigmoid(mask_teacher))
        merged_teacher = warped_img0_teacher * mask_teacher + warped_img1_teacher * (
            1 - mask_teacher
        )
        flow_list_teacher.append(flow_teacher)

        # Second teacher: refines the student's last flow with access to gt.
        flow_d, mask_teacher2, _ = teacher(
            torch.cat((*teacher_images, warped_f0, warped_f1, timestep, mask, last_feat), 1),
            flow,
            scale=2,
        )
        flow_teacher2 = enlarge_flow(flow + flow_d)
        mask_teacher2 = enlarge(torch.sigmoid(mask_teacher2))
        warped_img0_teacher = warp_fn(source0, flow_teacher2[:, :2])
        warped_img1_teacher = warp_fn(source1, flow_teacher2[:, 2:4])
        merged_teacher2 = warped_img0_teacher * mask_teacher2 + warped_img1_teacher * (
            1 - mask_teacher2
        )
        teacher_list.append(merged_teacher)
        teacher_list.append(merged_teacher2)

    if frame is not None:
        flow_list = frame.flows
    merged = []
    mask_out = []
    loss_cons = 0
    if has_gt:
        # The students chase the detached teacher flows. A target beyond the frame extent is meaningless (it samples
        # only the border), so it is clamped to it; the epsilon keeps the gradient of the norm finite where student
        # and target coincide (both saturated at the bound, or exactly equal).
        extent = float(max(gt.shape[2:]))
        target1 = flow_teacher.detach().clamp(-extent, extent)
        target2 = flow_teacher2.detach().clamp(-extent, extent)
    for i in range(n):
        mask_out.append(torch.sigmoid(mask_list[i]) if frame is None else frame.masks[i])
        if blended[i] is None:
            merged.append(warped[i][0] * mask_out[i] + warped[i][1] * (1 - mask_out[i]))
        else:
            merged.append(blended[i])
        if has_gt:
            loss_mask = (
                ((merged[i] - gt).abs().mean(1, True) > (merged_teacher - gt).abs().mean(1, True))
                .float()
                .detach()
            )
            loss_cons += (
                ((target1 - flow_list[i]) ** 2).sum(1, True).add(EPE_EPS).sqrt() * loss_mask
            ).mean() * cons_weight
            loss_mask = (
                ((merged[i] - gt).abs().mean(1, True) > (merged_teacher2 - gt).abs().mean(1, True))
                .float()
                .detach()
            )
            loss_cons += (
                ((target2 - flow_list[i]) ** 2).sum(1, True).add(EPE_EPS).sqrt() * loss_mask
            ).mean() * cons_weight

    loss_time = loss_cons * 0
    if has_gt:
        timestep_label = timestep_label.mean(3, True).mean(2, True)
        loss_time = (((pred_time - timestep_label) ** 2) * (timestep_label != 0.5).float()).mean()
    return FlowNetOutput(
        flow_list, mask_out[-1], merged, teacher_list, flow_list_teacher, loss_cons, loss_time
    )


OUTPUT_KERNELS = ('catmull_rom', 'bspline9')


class FlowNetCascade(nn.Module):
    def __init__(
        self,
        widths=(192, 128, 96, 64, 24),
        teacher_width=64,
        cons_weight=0.005,
        cascade='full',
        luma_input=False,
        depths=(8, 8, 8, 8, 8),
        dilations=None,
        area_downsample=False,
        output_kernel='catmull_rom',
        output_samples=(1, 1, 1, 1, 1),
        flow_gradient_blur=0,
        block4_output_stride=1,
        block4_image_stem=False,
        feature_stride=1,
        output_correction=False,
    ):
        """`area_downsample`: every block input is downsampled by area averaging (`area_resize`) instead of bilinear point
        samples: in `full` the block's whole input at 1/scale, in `level_res` the images and Encoder features of each
        level; flow and mask upsampling are unchanged.
        `depths`: number of ResConv layers in each of the five student blocks (the teacher keeps 8).
        `dilations`: per block, the dilation of each of its ResConv layers (padding = dilation); default all 1.
        `luma_input`: the encoder and the student blocks see only the Y plane of the frames; the
        blended output, the gt-guided teacher and the time predictor stay in color.
        `output_kernel`: how the blended frames of every block and both teachers sample the input frames: `catmull_rom`, or
        `bspline9`, the cubic B-spline with a 9-tap prefilter. The weights do not tell which one they were trained with.
        The warps a block reads are bilinear.
        `output_samples`: per block, how many positions of each input frame its blended frame reads (`blend_samples`). The teachers and
        the warps of the next block keep one.
        `flow_gradient_blur`: training only. The flow gradient of every blended frame is the mean of the sampled frame's own derivative and
        that of the frame blurred with this Gaussian sigma (pixels), which still points to the match when the flow is off by more than
        the kernel's two pixels (Jiang et al., ICCV 2019); 0 = its own only.
        `block4_output_stride`: 4 = block 4 still reads full-resolution inputs but predicts flow and mask on the 1/4 grid of its layers.
        `block4_image_stem`: of block 4's inputs only the warped images enter at full resolution (`ImageStem`).
        `feature_stride`: 2 = the Encoder's features have half the resolution of the frame; warps sample that map.
        `output_correction`: the output frames of blocks 2, 3 and 4 are sampled at flows that `FlowCorrection` has aligned on the two frames;
        the next block and the teachers get the network's own flow."""
        super().__init__()
        if cascade not in ('full', 'level_res'):
            raise ValueError(f'unknown cascade {cascade!r}')
        if output_kernel not in OUTPUT_KERNELS:
            raise ValueError(
                f'unknown output_kernel {output_kernel!r}; choose from {OUTPUT_KERNELS}'
            )
        if len(output_samples) != 5 or min(output_samples) < 1:
            raise ValueError(f'output_samples needs five positive numbers, not {output_samples}')
        special = (max(output_samples), block4_output_stride, block4_image_stem, feature_stride)
        if cascade != 'full' and (special != (1, 1, False, 1) or output_correction):
            raise ValueError(
                'output_samples > 1, block4_output_stride, block4_image_stem, feature_stride and output_correction require '
                'the full cascade'
            )
        if output_correction and max(output_samples) > 1:
            raise ValueError(
                'output_correction corrects one sample per frame, not output_samples > 1'
            )
        self.cons_weight = cons_weight
        self.cascade = cascade
        self.area_downsample = area_downsample
        self.output_kernel = output_kernel
        self.flow_gradient_blur = flow_gradient_blur
        self.feature_stride = feature_stride
        self.output_correction = output_correction
        self.output_samples = output_samples
        self.luma_input = luma_input
        self.image_channels = 1 if luma_input else 3
        pair = 2 * self.image_channels
        dilations = (None,) * 5 if dilations is None else dilations
        self.block0 = IFBlock(
            pair + 1 + 8,
            c=widths[0],
            depth=depths[0],
            dilations=dilations[0],
            samples=output_samples[0],
        )
        self.block1 = IFBlock(
            pair + 2 + 4 + 8 + 8,
            c=widths[1],
            depth=depths[1],
            dilations=dilations[1],
            samples=output_samples[1],
        )
        self.block2 = IFBlock(
            pair + 2 + 4 + 8 + 8,
            c=widths[2],
            depth=depths[2],
            dilations=dilations[2],
            samples=output_samples[2],
        )
        self.block3 = IFBlock(
            pair + 2 + 4 + 8 + 8,
            c=widths[3],
            depth=depths[3],
            dilations=dilations[3],
            samples=output_samples[3],
        )
        self.block4 = IFBlock(
            pair + 2 + 4 + 8 + 8,
            c=widths[4],
            depth=depths[4],
            dilations=dilations[4],
            samples=output_samples[4],
            output_stride=block4_output_stride,
            stem_channels=pair if block4_image_stem else None,
        )
        self.encode = Encoder(luma_input, feature_stride)
        self.teacher = IFBlock(TEACHER_IN_PLANES, c=teacher_width)
        self.caltime = make_caltime()

    def full_features(self, encoded):
        """Full-resolution feature map [B, 4, H, W] of an `encode` output (time predictor, teacher, first block)."""
        if self.feature_stride == 1:
            return encoded
        return F.interpolate(encoded, scale_factor=2, mode='bilinear', align_corners=False)

    def feature_warp(self, encoded, flow):
        """An `encode` output sampled at full resolution, moved by `flow`."""
        return (warp if self.feature_stride == 1 else warp_half_resolution)(encoded, flow)

    def level_source(self, img, features):
        """What a frame contributes to `level_res`, prepared once per frame: block image and features."""
        return torch.cat((self.block_image(img), features), 1)

    def level_input(self, source, size):
        """A frame's block image and features [B, c + 4, h, w] for a block at 1/scale: resized full-resolution maps."""
        return area_resize(source, size) if self.area_downsample else self.resize(source, size)

    def output_source(self, img):
        """A frame as `output_warp` reads it, prepared once per frame: what it samples and, while training with
        `flow_gradient_blur`, the blurred frame."""
        blurred = None
        if self.flow_gradient_blur and torch.is_grad_enabled():
            blurred = gaussian_blur(img, self.flow_gradient_blur)
        return bspline9_coefficients(img) if self.output_kernel == 'bspline9' else img, blurred

    def output_warp(self, source, flow):
        """A frame sampled for the blended output (`output_kernel`)."""
        sampled, blurred = source
        if self.output_kernel == 'bspline9':
            return warp_bspline(sampled, flow, blurred)
        return warp_catmull_rom(sampled, flow, blurred)

    def blend_samples(self, source0, source1, warped, flow, mask, maps, scale):
        """Output frame from several samples per frame: `warped` = the two frames at `flow` with logits `mask` and 0, and for every
        `SAMPLE_MAPS` channels of `maps` both frames at the flow plus an offset (in pixels at 1/`scale`), with their own logits; softmax
        over all. A pixel at a motion edge can so take either side from either frame. Zero maps give the blend of `warped` with
        sigmoid(mask)."""
        frames, logits = [*warped], [mask, torch.zeros_like(mask)]
        for m in maps.split(SAMPLE_MAPS, 1):
            moved = flow + m[:, :4] * scale
            frames.append(self.output_warp(source0, moved[:, :2]))
            frames.append(self.output_warp(source1, moved[:, 2:]))
            logits += [mask + m[:, 4:5], m[:, 5:6]]
        weights = torch.cat(logits, 1).softmax(1).split(1, 1)
        return sum(w * f for w, f in zip(weights, frames))

    def block_image(self, img):
        """What the student blocks see of a BGR frame."""
        return luma(img) if self.luma_input else img

    @staticmethod
    def resize(x, size):
        if x.shape[-2:] == size:
            return x
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

    def level_res(self, blocks, scale, img0, img1, f0, f1, timestep):
        """Keep the refinement state on the current grid, with flow in full-frame pixels."""
        h, w = img0.shape[-2:]
        c = self.image_channels
        source0, source1 = self.level_source(img0, f0), self.level_source(img1, f1)
        flows, masks, feats = [], [], []
        state = None
        for block, s in zip(blocks, scale):
            size = (h // s, w // s)
            a, b = self.level_input(source0, size), self.level_input(source1, size)
            t = self.resize(timestep, size)
            if state is None:
                raw = block.decode(torch.cat((a[:, :c], b[:, :c], a[:, c:], b[:, c:], t), 1))
                flow = raw[:, :4] * s
            else:
                state = self.resize(state, size)
                flow = state[:, :4]
                local_flow = flow / s
                a = warp(a, local_flow[:, :2])
                b = warp(b, local_flow[:, 2:])
                inputs = torch.cat(
                    (a[:, :c], b[:, :c], a[:, c:], b[:, c:], t, state[:, 4:], local_flow), 1
                )
                raw = block.decode(inputs)
                flow = flow + raw[:, :4] * s
            state = torch.cat((flow, raw[:, 4:]), 1)
            flows.append(flow)
            masks.append(raw[:, 4:5])
            feats.append(raw[:, 5:])
        return flows, masks, feats

    def frame_maps(self, frames, x, timestep, flow_list, mask_list, sources):
        """(`FrameMaps`, per block both `frames` sampled for the output). `x`: the network's picture of `frames`, `sources` its images as
        `output_warp` reads them."""
        size, picture = frames.shape[-2:], x.shape[-2:]
        enlarge = lambda m: self.resize(m, size)
        ratio = x.new_tensor([size[1] / picture[1], size[0] / picture[0]] * 2).view(1, 4, 1, 1)

        def enlarge_flow(flow):
            return flow if size == picture else enlarge(flow) * ratio

        flows = [enlarge_flow(f) for f in flow_list]
        masks = [enlarge(torch.sigmoid(m)) for m in mask_list]
        img0, img1 = frames[:, :3], frames[:, 3:6]
        at_output = list(flows)
        if self.output_correction:
            correct = FlowCorrection(luma(img0), luma(img1))
            at_output[2:] = [correct(f, timestep[:, :, :1, :1]) for f in flows[2:]]
        frame_sources = sources
        if size != picture:
            frame_sources = self.output_source(img0), self.output_source(img1)
        warped = [
            tuple(self.output_warp(s, f[:, c : c + 2]) for s, c in zip(frame_sources, (0, 2)))
            for f in at_output
        ]
        teacher_images = None
        if x.shape[1] == 9:
            last = flow_list[-1]
            images = [self.output_warp(s, last[:, c : c + 2]) for s, c in zip(sources, (0, 2))]
            teacher_images = torch.cat((*images, x[:, 6:]), 1)
        maps = FrameMaps(flows, masks, teacher_images, enlarge_flow, enlarge)
        return maps, warped, frame_sources

    def forward(
        self,
        x,
        timestep=0.5,
        scale=(16, 8, 4, 2, 1),
        use_pred_time=False,
        max_blocks=None,
        picture=None,
    ):
        """x = cat(img0, img1[, gt]). With gt the teachers and time predictor run (training and
        held-out loss); without it this is the inference graph. `use_pred_time` feeds the time
        predictor's output instead of `timestep` to the student blocks. `picture` = (h, w): the network sees the frames reduced to that
        size; its flows and blend weights are enlarged bilinearly, the output is sampled from the frames and compared with their gt."""
        frames = x
        if picture is not None:
            if self.cascade != 'full' or max(self.output_samples) > 1:
                raise ValueError(
                    'a reduced picture needs the full cascade and one sample per frame'
                )
            x = F.interpolate(x, size=picture, mode='bilinear', align_corners=False, antialias=True)
        img0 = x[:, :3]
        img1 = x[:, 3:6]
        encoded0, encoded1 = self.encode(img0), self.encode(img1)
        f0, f1 = self.full_features(encoded0), self.full_features(encoded1)
        source0, source1 = self.output_source(img0), self.output_source(img1)

        timestep = timestep_maps(x, timestep)
        timestep_label = timestep.clone()
        gt = x[:, 6:]
        pred_time = None
        if gt.shape[1] == 3:
            pred_time = predict_time(self.caltime, x, f0, f1)
            if use_pred_time:
                timestep = pred_time.repeat(1, 1, img0.shape[2], img0.shape[3])
        flow_list = []
        mask_list = []
        feat_list = []
        warped = []
        blended = [None] * 5
        separate = (
            picture is not None or self.output_correction
        )  # output frames follow after the blocks
        warped_img0 = img0
        warped_img1 = img1
        flow = mask = feat = warped_f0 = warped_f1 = None
        stu = [self.block0, self.block1, self.block2, self.block3, self.block4]
        if max_blocks is not None:
            if gt.shape[1] or not 1 <= max_blocks <= len(stu):
                raise ValueError('max_blocks must select 1..5 student blocks in inference')
            stu = stu[:max_blocks]
        if self.cascade == 'level_res':
            flows, masks, feats = self.level_res(stu, scale, img0, img1, f0, f1, timestep)
            size = img0.shape[-2:]
            # Full-size renders are loss outputs, never inputs to a subsequent student block.
            flow_list = [self.resize(f, size) for f in flows]
            mask_list = [self.resize(m, size) for m in masks]
            feat_list = [self.resize(f[:, :1], size) for f in feats]
            feat = self.resize(feats[-1], size)
            warped = [
                (self.output_warp(source0, f[:, :2]), self.output_warp(source1, f[:, 2:]))
                for f in flow_list
            ]
            flow = flow_list[-1]
            warped_f0, warped_f1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:])
        for i, block in enumerate(stu if self.cascade == 'full' else ()):
            if flow is not None:
                flow_d, mask, feat = block(
                    torch.cat(
                        (
                            self.block_image(warped_img0),
                            self.block_image(warped_img1),
                            warped_f0,
                            warped_f1,
                            timestep,
                            mask,
                            feat,
                        ),
                        1,
                    ),
                    flow,
                    scale=scale[i],
                    area=self.area_downsample,
                )
                flow = flow + flow_d
            else:
                flow, mask, feat = block(
                    torch.cat(
                        (self.block_image(img0), self.block_image(img1), f0, f1, timestep), 1
                    ),
                    None,
                    scale=scale[i],
                    area=self.area_downsample,
                )
            feat, sample_maps = feat[:, :8], feat[:, 8:]
            mask_list.append(mask)
            flow_list.append(flow)
            feat_list.append(feat[:, :1])
            warped_img0 = warp(img0, flow[:, :2])
            warped_img1 = warp(img1, flow[:, 2:4])
            warped_f0 = self.feature_warp(encoded0, flow[:, :2])
            warped_f1 = self.feature_warp(encoded1, flow[:, 2:4])
            if separate:
                continue
            warped.append(
                (self.output_warp(source0, flow[:, :2]), self.output_warp(source1, flow[:, 2:4]))
            )
            if sample_maps.shape[1]:
                blended[i] = self.blend_samples(
                    source0, source1, warped[-1], flow, mask, sample_maps, scale[i]
                )
        frame = None
        if separate:
            frame, warped, (source0, source1) = self.frame_maps(
                frames, x, timestep, flow_list, mask_list, (source0, source1)
            )
            gt = frames[:, 6:]
        return finish_cascade(
            self.teacher,
            self.cons_weight,
            self.output_warp,
            source0,
            source1,
            gt,
            timestep,
            timestep_label,
            pred_time,
            flow_list,
            mask_list,
            feat_list,
            warped,
            (warped_f0, warped_f1),
            feat,
            blended,
            frame,
        )
