"""Every format computes the picture that rife.py computes."""

import hashlib
import importlib.util
import sys
import urllib.request
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools'), str(ROOT / 'training')]

import from_training
import to_litert
import to_onnx
from resize_litert import resized

import rife

GGUF = 'https://github.com/playeriv65/rife.cpp/releases/download/models-20261230/rife-4.25-lite-enhanced-20261223.gguf'
GGUF_HASH = '272865839c49405985e58851e9ffaf49024c0d9509e14db5138dbd6403c9befb'


@pytest.fixture(scope='module')
def net():
    return rife.RIFE.load(to_onnx.WEIGHTS)


def pictures(h, w):
    """Two pictures with a motion of (6, -10) pixels, of a pattern so coarse that this is the only one that fits: else rounding decides between several"""
    g = torch.Generator().manual_seed(0)
    big = F.interpolate(torch.rand(1, 3, h // 12, w // 12, generator=g), size=(h + 10, w + 10), mode='bicubic').clamp(0, 1)
    return big[:, :, :h, 10:], big[:, :, 6 : 6 + h, :w]


def largest_difference(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).max()


def test_the_training_network():
    """Random weights, the training's own code; both outputs that the levels use"""
    from model.factory import build_flownet
    from model.recipe import load_recipe

    recipe = load_recipe(ROOT / 'training/configs/recipe_v4.25.lite.luma_input.bspline9.block4_luma_only.aux_weight1.toml')
    torch.manual_seed(0)
    trained = build_flownet(recipe).eval()
    ours = rife.RIFE()
    ours.load_state_dict(from_training.convert(trained.state_dict()))
    first, second = pictures(256, 384)
    with torch.no_grad():
        for t in (0.5, 0.2):
            pair = torch.cat((first.flip(1), second.flip(1)), 1)  # it computes in BGR
            made = trained(pair, t, scale=recipe['student_scale']['default']).merged
            for block in (3, 4):
                assert largest_difference(ours(first, second, t, f'all/{block}', refine=False), made[block].flip(1)) < 1e-4


def rounded(net):
    """With weights in 16 bits, as in the GGUF and LiteRT files"""
    half = rife.RIFE()
    half.load_state_dict({k: v.half().float() for k, v in net.state_dict().items()})
    return half.eval().requires_grad_(False)


def rife_cpp():
    """The package rife-cpp; its module has the name of our file"""
    try:
        path = metadata.distribution('rife-cpp').locate_file('rife/__init__.py')
    except metadata.PackageNotFoundError:
        pytest.skip('rife-cpp is not installed')
    spec = importlib.util.spec_from_file_location('rife_cpp', path)
    sys.modules['rife_cpp'] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('level, size', [('360/3', (479, 853)), ('720/4', (720, 1280)), ('480/3', (1200, 1920))])
@pytest.mark.parametrize('refine', [True, False])
def test_the_pictures_of_rife_cpp(net, level, size, refine):
    """The package on the processor, with a run of the network for every time and every step of the correction everywhere. The last size is corrected from 1/4 on"""
    engine = rife_cpp()
    off = ['shared_run', 'local_correction', 'sparse_motion'] + ['correction'] * (not refine)
    between = engine.Interpolator(level=level, device=-1, off=off)
    first, second = pictures(*size)
    arrays = [v[0].permute(1, 2, 0).contiguous().numpy() for v in (first, second)]
    for t in (0.5, 0.2):
        made = np.asarray(between(*arrays, t)).transpose(2, 0, 1)[None]
        ours, other = (rounded(net)(first, second, t, level, refine=v) for v in (refine, not refine))
        assert np.abs(made - ours.numpy()).mean() < 1.5e-4  # it computes in 16 bits
        if t == 0.5 or size[0] == 1200:
            assert np.abs(made - other.numpy()).mean() > 3 * np.abs(made - ours.numpy()).mean()


def test_the_weights_of_rife_cpp(net, tmp_path):
    gguf = pytest.importorskip('gguf')
    path = tmp_path / 'model.gguf'
    urllib.request.urlretrieve(GGUF, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == GGUF_HASH
    theirs = {t.name: t.data for t in gguf.GGUFReader(path).tensors}
    ours = net.state_dict()
    assert theirs.keys() == ours.keys()
    assert all(np.array_equal(theirs[k], v.half().numpy()) for k, v in ours.items())


@pytest.mark.parametrize('level', ['480/3', '720/4'])
def test_onnx_of_any_size(net, tmp_path, level):
    ort = pytest.importorskip('onnxruntime')
    to_onnx.convert(net, level, tmp_path / 'any.onnx')
    session = ort.InferenceSession(tmp_path / 'any.onnx', providers=['CPUExecutionProvider'])
    for size in ((384, 640), (479, 853), (720, 406)):
        first, second = pictures(*size)
        for t in (0.5, 0.2):
            inputs = {'first': first.numpy(), 'second': second.numpy(), 't': np.float32([t])}
            assert largest_difference(session.run(None, inputs)[0], net(first, second, t, level)) < 1e-3


def test_onnx_of_one_size(net, tmp_path):
    ort = pytest.importorskip('onnxruntime')
    to_onnx.convert(net, '720/4', tmp_path / 'one.onnx', (360, 640))
    session = ort.InferenceSession(tmp_path / 'one.onnx', providers=['CPUExecutionProvider'])
    first, second = pictures(360, 640)
    inputs = {'first': first.numpy(), 'second': second.numpy(), 't': np.float32([0.2])}
    assert largest_difference(session.run(None, inputs)[0], net(first, second, 0.2, '720/4')) < 1e-3


def litert(path):
    from ai_edge_litert.interpreter import Interpreter

    return Interpreter(str(path))


@pytest.mark.parametrize('level, size', [('all/3', (250, 370)), ('all/4', (256, 384)), ('360/3', (720, 480))])
def test_litert(net, tmp_path, level, size):
    """The file for the processor is computed; that for the GPU has the same graph with another operator for the samples"""
    pytest.importorskip('litert_torch')
    first, second = pictures(*size)
    want = rounded(net)(first, second, 0.4, level, refine=False).permute(0, 2, 3, 1)
    to_litert.convert_one(net, size[::-1], level, tmp_path / 'cpu.tflite', cpu=True)
    cpu = litert(tmp_path / 'cpu.tflite')
    cpu.allocate_tensors()
    values = [first.permute(0, 2, 3, 1).numpy(), second.permute(0, 2, 3, 1).numpy(), np.full((1, 1, 1, 1), 0.4, np.float32)]
    for place, value in zip(sorted(cpu.get_input_details(), key=lambda d: d['name']), values, strict=True):
        cpu.set_tensor(place['index'], value)
    cpu.invoke()
    assert 'BATCH_MATMUL' not in {op['op_name'] for op in cpu._get_ops_details()}  # the delegate does not take it
    assert largest_difference(cpu.get_tensor(cpu.get_output_details()[0]['index']), want) < 1e-3


def test_litert_of_any_size(net, tmp_path):
    """With another size set it is, byte for byte, the file that is made for that size"""
    pytest.importorskip('litert_torch')
    to_litert.convert_any(net, 'all/3', tmp_path / 'any.tflite')
    to_litert.convert_one(net, (854, 482), 'all/3', tmp_path / 'one.tflite')
    one = (tmp_path / 'one.tflite').read_bytes()
    made = resized((tmp_path / 'any.tflite').read_bytes(), 854, 482)
    assert made[: len(one)] == one and len(made) < len(one) + 40000
    gpu = litert(tmp_path / 'any.tflite')
    used = {op['op_name'] for op in gpu._get_ops_details()}
    assert 'Resampler' in used and used <= TAKEN_BY_THE_GPU
    assert max(len(t['shape']) for t in gpu.get_tensor_details()) == 4
    assert list(gpu.get_input_details()[0]['shape']) == [1, 576, 1024, 3]


# Of the operators in tflite/delegates/gpu/common/model_builder.cc of LiteRT those that the files use
TAKEN_BY_THE_GPU = set(
    'ADD AVERAGE_POOL_2D CONCATENATION CONV_2D CUMSUM DEPTHWISE_CONV_2D DEPTH_TO_SPACE DEQUANTIZE DIV FLOOR FULLY_CONNECTED LEAKY_RELU '
    'LOGISTIC MAXIMUM MINIMUM MUL PAD REDUCE_MAX RELU_0_TO_1 '
    'RESHAPE RESIZE_BILINEAR Resampler SLICE STRIDED_SLICE SUB SUM TRANSPOSE TRANSPOSE_CONV'.split()
)
