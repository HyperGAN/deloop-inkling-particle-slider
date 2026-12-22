import pytest
import torch

pytest.importorskip("particle_sliders.audio")
from deloop_inkling.empf.empf_critic import AudioResponseCritic, ResponseSkipCritic


def test_direct_response_connection_starts_at_stock_and_receives_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        stock = AudioResponseCritic(12, 3)
        torch.manual_seed(18)
        trial = ResponseSkipCritic(12, 3)
        responses = torch.randn(2, 12)
        condition = torch.randn(2, 3)
    assert torch.equal(stock(responses, condition), trial(responses, condition))
    trial(responses, condition).sum().backward()
    torch.testing.assert_close(
        trial.shortcut_weight.grad, responses.sum(0, keepdim=True)
    )
    with torch.no_grad():
        trial.shortcut_weight.fill_(0.5)
    torch.testing.assert_close(
        trial(responses, condition) - stock(responses, condition),
        0.5 * responses.sum(1),
    )
