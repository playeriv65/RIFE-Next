"""Every format computes the picture that rife.py computes."""

import hashlib
import sys
import urllib.request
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

import rife

GGUF = 'https://github.com/playeriv65/rife.cpp/releases/download/models-20261223/rife-4.25.lite-exits.gguf'
GGUF_HASH = '272865839c49405985e58851e9ffaf49024c0d9509e14db5138dbd6403c9befb'


@pytest.fixture(scope='module')
def net():
    return rife.RIFE.load(to_onnx.WEIGHTS)


def pictures(h, w):
    """Two pictures with a motion of (6, -10) pixels"""
    g = torch.Generator().manual_seed(0)
    big = F.interpolate(torch.rand(1, 3, h // 8, w // 8, generator=g), size=(h + 10, w + 10), mode='bicubic').clamp(0, 1)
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
                assert largest_difference(ours(first, second, t, f'all/{block}'), made[block].flip(1)) < 1e-4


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


@pytest.fixture
def restored():
    kept = rife.sample, rife.spline, rife.reduce
    yield
    rife.sample, rife.spline, rife.reduce = kept


@pytest.mark.parametrize('level', ['all/3', 'all/4'])
def test_litert(net, tmp_path, level, restored):
    """The file for the CPU is computed; that for the GPU has the same graph with another operator for the samples"""
    pytest.importorskip('litert_torch')
    from ai_edge_litert.interpreter import Interpreter

    first, second = pictures(256, 384)
    half = rife.RIFE()
    half.load_state_dict({k: v.half().float() for k, v in net.state_dict().items()})  # as in the file
    want = half.eval().requires_grad_(False)(first, second, 0.4, level).permute(0, 2, 3, 1)
    to_litert.convert(net, 256, 384, level, tmp_path / 'cpu.tflite', cpu=True)
    cpu = Interpreter(str(tmp_path / 'cpu.tflite'))
    cpu.allocate_tensors()
    values = [first.permute(0, 2, 3, 1).numpy(), second.permute(0, 2, 3, 1).numpy(), np.full((1, 1, 1, 1), 0.4, np.float32)]
    for place, value in zip(sorted(cpu.get_input_details(), key=lambda d: d['name']), values, strict=True):
        cpu.set_tensor(place['index'], value)
    cpu.invoke()
    assert largest_difference(cpu.get_tensor(cpu.get_output_details()[0]['index']), want) < 1e-3

    to_litert.convert(net, 256, 384, level, tmp_path / 'gpu.tflite')
    gpu = Interpreter(str(tmp_path / 'gpu.tflite'))
    used = {op['op_name'] for op in gpu._get_ops_details()}
    assert 'Resampler' in used and used <= TAKEN_BY_THE_GPU
    assert max(len(t['shape']) for t in gpu.get_tensor_details()) == 4


# Of the operators in tflite/delegates/gpu/common/model_builder.cc of LiteRT those that the files use
TAKEN_BY_THE_GPU = set(
    'ADD CONCATENATION CONV_2D DEPTHWISE_CONV_2D DEQUANTIZE DIV FLOOR FULLY_CONNECTED LEAKY_RELU LOGISTIC MAXIMUM MINIMUM MUL PAD RELU_0_TO_1 '
    'RESHAPE RESIZE_BILINEAR Resampler SLICE STRIDED_SLICE SUB SUM TRANSPOSE TRANSPOSE_CONV'.split()
)
