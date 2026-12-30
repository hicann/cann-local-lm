import pytest
import torch
import torch.nn as nn

from dopt_lm.opt_funcs.weight_quant_ptq.ptq_algo_awq import awq_algo, awq_loop
from dopt_lm.opt_funcs.weight_quant_ptq.ptq_algo_awq.awq_algo import (
    AdjacencyCollector,
    _clip_quantize,
    _quant_error,
    fold_scale_into_norm,
    group_quantize_layer,
    is_norm_module,
    search_module_scale,
    search_weight_clip,
)


def test_is_norm_module_matches_std_and_custom_norms():
    class Qwen3_5RMSNorm(nn.Module):
        # 自定义 RMSNorm 不继承 nn.RMSNorm, 必须靠类名+1D weight 识别
        def __init__(self, dim):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return x

    assert is_norm_module(nn.LayerNorm(4))
    assert is_norm_module(Qwen3_5RMSNorm(4))
    assert not is_norm_module(nn.Linear(4, 2))
    assert not is_norm_module(object())


def test_quant_error_metric_branches_and_validation():
    w = torch.tensor([[1.0, -2.0], [0.5, 0.25]])
    q = torch.zeros_like(w)
    x_mean = torch.tensor([1.0, 2.0])

    min_err = _quant_error(w, q, x_mean, "min")
    torch.testing.assert_close(
        min_err,
        torch.tensor(1.0**2.4 + 2.0**2.4 + 0.5**2.4 + 0.25**2.4),
        rtol=1e-5,
        atol=1e-6,
    )
    assert _quant_error(w, q, x_mean, "max").item() > 0
    # mix: sum_ij diff_ij^2 * x_mean_j^2 = 1 + 16 + 0.25 + 0.25
    torch.testing.assert_close(
        _quant_error(w, q, x_mean, "mix"), torch.tensor(17.5), rtol=1e-5, atol=1e-6
    )

    with pytest.raises(ValueError, match="unsupported awq metric"):
        _quant_error(w, q, x_mean, "bad-metric")


def test_search_module_scale_beats_no_scaling():
    torch.manual_seed(23)
    w = torch.randn(8, 16)
    x_mean = torch.rand(16) * 3 + 0.1

    scale = search_module_scale([w], x_mean, bit=4, group_size=8, n_grid=10)

    assert scale.shape == (16,)
    assert torch.isfinite(scale).all()
    assert (scale > 0).all()
    # ratio=0 (恒等缩放) 在网格内, 折叠后真实输出误差必不劣于不缩放
    q_none, _, _ = _clip_quantize(w, 4, 8, True, 1.0)
    q_scaled, _, _ = _clip_quantize(w * scale.view(1, -1), 4, 8, True, 1.0)
    err_none = _quant_error(w, q_none, x_mean, "mix").item()
    err_scaled = _quant_error(w, q_scaled / scale.view(1, -1), x_mean, "mix").item()
    assert err_scaled <= err_none + 1e-6


def test_search_module_scale_evaluates_post_fold_output_error():
    """Verify scale search minimizes ||(W - Q(W*s)/s) * x_mean||^2 rather than ||(W*s - Q(W*s)) * x_mean||^2."""
    torch.manual_seed(0)
    w = torch.randn(16, 8)
    w[:, 0] = 0.0
    w[:, 4] = 2.0
    x_mean = torch.tensor([1000.0, 1.0, 1.0, 1.0, 20.0, 5.0, 5.0, 5.0])

    scale = search_module_scale([w], x_mean, bit=4, group_size=4, n_grid=20)
    q_none, _, _ = _clip_quantize(w, 4, 4, True, 1.0)
    q_scaled, _, _ = _clip_quantize(w * scale.view(1, -1), 4, 4, True, 1.0)
    err_none = _quant_error(w, q_none, x_mean, "mix").item()
    err_scaled = _quant_error(w, q_scaled / scale.view(1, -1), x_mean, "mix").item()
    assert err_scaled <= err_none + 1e-6


def test_search_module_scale_uniform_stats_yield_identity_scale():
    torch.manual_seed(24)
    scale = search_module_scale([torch.randn(4, 8)], torch.ones(8), bit=4, group_size=4)

    torch.testing.assert_close(scale, torch.ones(8), rtol=1e-5, atol=1e-6)


def test_search_module_scale_zero_stats_stay_finite():
    scale = search_module_scale(
        [torch.randn(2, 6)], torch.zeros(6), bit=4, group_size=3
    )

    assert torch.isfinite(scale).all()
    assert (scale > 0).all()


def test_search_weight_clip_reduces_outlier_damage():
    # 激活感知裁剪: 正半轴离群通道 (主导 |max|) 的激活极小, mix 度量按
    # x_mean^2 加权后裁掉它换取其余通道更细的量化格点。
    torch.manual_seed(29)
    w = torch.randn(4, 8)
    w[:, 0] = 6.0
    x_mean = torch.ones(8)
    x_mean[0] = 0.01

    clipped = search_weight_clip(
        w, x_mean, bit=4, group_size=8, n_grid=20, maxshrink=0.8
    )

    assert clipped.shape == w.shape
    assert torch.isfinite(clipped).all()
    # 对称收缩: 正离群值也必须被收紧 (只 clamp(min) 的旧行为会让正侧保持 6.0)
    assert clipped.abs().max() < w.abs().max()
    err_plain = _quant_error(
        w, _clip_quantize(w, 4, 8, True, 1.0)[0], x_mean, "mix"
    ).item()
    err_clip = _quant_error(
        clipped, _clip_quantize(clipped, 4, 8, True, 1.0)[0], x_mean, "mix"
    ).item()
    assert err_clip < err_plain


def test_layer_zero_catcher_bounds_and_dedicated_abort():
    from dopt_lm.opt_funcs.weight_quant_ptq.ptq_algo_awq.awq_loop import (
        _BlockInputSink,
        _LayerZeroAbort,
        _LayerZeroCatcher,
    )

    sink = _BlockInputSink(torch.zeros(2, 3, 4))
    catcher = _LayerZeroCatcher(nn.Identity(), sink)

    # 正常捕获: 中断信号是专用异常类, 而非 ValueError
    with pytest.raises(_LayerZeroAbort):
        catcher(torch.randn(3, 4), attention_mask=None, position_ids=None)
    assert sink.next_slot == 1
    with pytest.raises(_LayerZeroAbort):
        catcher(torch.randn(3, 4), attention_mask=None, position_ids=None)

    # 超出 nsamples 的批次给出明确报错而不是裸 IndexError
    with pytest.raises(RuntimeError, match="more batches than nsamples"):
        catcher(torch.randn(3, 4), attention_mask=None, position_ids=None)


def test_fold_scale_into_norm_is_mathematically_neutral():
    torch.manual_seed(31)
    norm = nn.LayerNorm(4)
    linears = [nn.Linear(4, 3, bias=False) for _ in range(2)]
    original_weights = [lin.weight.data.clone() for lin in linears]
    original_norm_weight = norm.weight.data.clone()
    original_norm_bias = norm.bias.data.clone()
    scale = torch.tensor([1.0, 2.0, 0.5, 4.0])
    x = torch.randn(2, 4)
    reference = torch.cat([lin(norm(x)) for lin in linears], dim=0)

    fold_scale_into_norm(norm, linears, scale)

    torch.testing.assert_close(
        norm.weight.data, original_norm_weight / scale, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        norm.bias.data, original_norm_bias / scale, rtol=1e-5, atol=1e-6
    )
    for linear, original in zip(linears, original_weights):
        torch.testing.assert_close(
            linear.weight.data, original * scale.view(1, -1), rtol=1e-5, atol=1e-6
        )
    folded = torch.cat([lin(norm(x)) for lin in linears], dim=0)
    torch.testing.assert_close(folded, reference, rtol=1e-4, atol=1e-4)


def test_group_quantize_layer_packs_gptq_layout_and_stays_on_grid():
    torch.manual_seed(37)
    layer = nn.Linear(4, 3, bias=False)

    quantizer = group_quantize_layer(layer, bit=4, group_size=2)

    assert quantizer.group_scale.shape == (6, 1)
    assert quantizer.group_zero.shape == (6, 1)
    assert quantizer.group_scale.device.type == "cpu"
    assert torch.all(quantizer.group_zero == 8)  # sym 4-bit 零点恒为 2^(bit-1)
    # fake-quant 权重在格点上: round(w/s)*s 精确重建 (行 × 组 × 组内)
    scale = quantizer.group_scale.view(3, 2, 1)
    grid_w = layer.weight.data.reshape(3, 2, 2)
    torch.testing.assert_close(
        torch.round(grid_w / scale) * scale, grid_w, rtol=1e-5, atol=1e-6
    )


class ToyBlock(nn.Module):
    """norm1 -> q/k/v (可折叠), o_proj 前接 attention, down_proj 前接激活."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(4)
        self.q_proj = nn.Linear(4, 3, bias=False)
        self.k_proj = nn.Linear(4, 3, bias=False)
        self.v_proj = nn.Linear(4, 3, bias=False)
        self.o_proj = nn.Linear(3, 4, bias=False)
        self.act = nn.ReLU()
        self.down_proj = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        hidden = self.norm1(x)
        attn = self.q_proj(hidden) + self.k_proj(hidden) + self.v_proj(hidden)
        return self.down_proj(self.act(self.o_proj(attn)))


def _run_collector(block, batches):
    collector = AdjacencyCollector()
    handles = []
    linear_modules = {}
    norm_modules = {}
    for name, module in block.named_modules():
        if isinstance(module, nn.Linear):
            linear_modules[name] = module
            handles.append(
                module.register_forward_pre_hook(collector.linear_hook(name))
            )
        elif is_norm_module(module):
            norm_modules[name] = module
            handles.append(module.register_forward_hook(collector.norm_hook(name)))
    for batch in batches:
        block(batch)
    for h in handles:
        h.remove()
    return collector, norm_modules, linear_modules


def test_adjacency_finds_norm_groups_and_skips_act_fed_linears():
    torch.manual_seed(41)
    block = ToyBlock()
    # 两个 batch 验证 norm 槽位"最新输出"逻辑 (每个前向产生新张量)
    collector, norms, linears = _run_collector(
        block, [torch.randn(2, 5, 4), torch.randn(2, 5, 4)]
    )

    groups = collector.foldable_groups(set(linears), norms, linears)

    assert groups == {"norm1": ["q_proj", "k_proj", "v_proj"]}
    assert collector.linear_inputs["o_proj"] is None
    assert collector.linear_inputs["down_proj"] is None
    x_mean = collector.x_mean("q_proj")
    assert x_mean.shape == (4,)
    assert torch.isfinite(x_mean).all()


def test_adjacency_x_mean_matches_expected_channel_means():
    torch.manual_seed(43)
    block = ToyBlock()
    batch = torch.randn(6, 4)
    # q_proj 实际消费的是 norm1(batch) (默认 LayerNorm weight=1/bias=0)
    expected = block.norm1(batch).detach().abs().mean(dim=0)
    collector, _, _ = _run_collector(block, [batch])

    torch.testing.assert_close(
        collector.x_mean("q_proj"), expected, rtol=1e-5, atol=1e-6
    )


def test_adjacency_skips_group_when_consumer_not_quantized():
    block = ToyBlock()
    collector, norms, linears = _run_collector(block, [torch.randn(1, 3, 4)])

    # k_proj 消费 norm1 但不在量化集合内 -> 整组跳过折叠
    groups = collector.foldable_groups({"q_proj", "v_proj"}, norms, linears)

    assert groups == {}


def test_adjacency_skips_group_on_norm_width_mismatch():
    class MismatchNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(3))  # 宽度 != in_features(4)

        def forward(self, x):
            return x  # 恒等前向 (宽度不匹配也能跑), 只验证 numel 守卫

    block = ToyBlock()
    block.norm1 = MismatchNorm()
    collector, norms, linears = _run_collector(block, [torch.randn(1, 4)])

    groups = collector.foldable_groups(set(linears), norms, linears)

    assert groups == {}


class LlamaStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])


def test_awq_weight_quant_loop_wires_dependencies_and_returns_state(monkeypatch):
    model = LlamaStub()
    model.eval = lambda: model
    expected_state = model.state_dict()
    calls = []
    monkeypatch.setattr(
        awq_loop, "get_llama", lambda *a: calls.append(("model", a)) or model
    )
    monkeypatch.setattr(
        awq_loop,
        "paser_quant_config",
        lambda *a: calls.append(("config", a)) or {"layer": {}},
    )
    monkeypatch.setattr(
        awq_loop,
        "get_loaders",
        lambda *a, **k: calls.append(("loader", a, k)) or (["batch"], None),
    )
    monkeypatch.setattr(
        awq_loop,
        "awq_sequential",
        lambda *a: calls.append(("sequential", a)) or {"q": "value"},
    )

    quantizers, state = awq_loop.weight_quant_loop(
        "model-path",
        ["data.json"],
        nsamples=4,
        seed=5,
        seq_len=8,
        quant_config="layers.json",
        awq_config={"metric": "max"},
    )

    assert quantizers == {"q": "value"}
    assert state.keys() == expected_state.keys()
    assert awq_loop.args.nsamples == 4
    assert awq_loop.args.awq_config == {"metric": "max"}
    assert awq_loop.args.quant_config == {"layer": {}}


def test_ptq_quant_pipline_rejects_unknown_method():
    from dopt_lm.opt_funcs.eco_stage import train

    with pytest.raises(ValueError, match="unsupported quant_method"):
        train.ptq_quant_pipline(
            "model", {"dataset": {"train_files": []}}, quant_method="bad"
        )


def test_awq_algo_module_exports():
    for name in (
        "search_module_scale",
        "search_weight_clip",
        "fold_scale_into_norm",
        "group_quantize_layer",
    ):
        assert callable(getattr(awq_algo, name))
