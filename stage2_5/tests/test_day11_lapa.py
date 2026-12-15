import torch

from stage2_5.labs.day11_lapa import (
    LAPAToyModel,
    classification_step,
    copy_pretrained_backbone,
    make_synthetic_lapa_batch,
)


def test_synthetic_batch_shapes_and_labels() -> None:
    obs, language, next_obs, latent, action = make_synthetic_lapa_batch(
        20, torch.Generator().manual_seed(0)
    )
    assert obs.shape == next_obs.shape == (20, 2)
    assert language.shape == (20, 4)
    assert latent.shape == action.shape == (20,)
    assert torch.allclose(language.sum(dim=-1), torch.ones(20))


def test_model_head_shapes() -> None:
    model = LAPAToyModel(num_latents=6, num_actions=4)
    obs = torch.randn(5, 2)
    language = torch.eye(4)[torch.tensor([0, 1, 2, 3, 0])]
    assert model.latent_logits(obs, language).shape == (5, 6)
    assert model.action_logits(obs, language).shape == (5, 4)


def test_latent_step_updates_backbone_but_not_action_head() -> None:
    torch.manual_seed(1)
    model = LAPAToyModel()
    obs, language, _, latent, _ = make_synthetic_lapa_batch(32)
    action_before = model.action_head.weight.detach().clone()
    backbone_before = model.backbone[0].weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = classification_step(model, optimizer, obs, language, latent, "latent")
    assert loss > 0
    assert torch.equal(action_before, model.action_head.weight)
    assert not torch.equal(backbone_before, model.backbone[0].weight)


def test_copy_pretrained_backbone_is_equal_but_independent() -> None:
    source = LAPAToyModel()
    target = LAPAToyModel()
    copy_pretrained_backbone(source, target)
    for source_parameter, target_parameter in zip(
        source.backbone.parameters(), target.backbone.parameters()
    ):
        assert torch.equal(source_parameter, target_parameter)
        assert source_parameter.data_ptr() != target_parameter.data_ptr()


def test_action_step_returns_finite_loss() -> None:
    model = LAPAToyModel()
    obs, language, _, _, action = make_synthetic_lapa_batch(32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss = classification_step(model, optimizer, obs, language, action, "action")
    assert torch.isfinite(torch.tensor(loss))
