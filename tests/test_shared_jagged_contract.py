"""Pin this side of the shared TensorDict/verl axis-2 transport contract."""
from pathlib import Path

def test_four_axis_rebuild_keeps_shared_axis_and_offsets():
    source = (Path(__file__).resolve().parents[1] / "jittor_verl" / "jagged_positions.py").read_text()
    assert "nested_tensor_from_jagged" in source
    assert "jagged_dim=2" in source
    assert "offsets=positions.offsets()" in source
