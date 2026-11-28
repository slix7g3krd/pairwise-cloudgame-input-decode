import pytest
import av.cloudgame as mod

CASES = [
    ("cgm_input_sequence_reorder", (1,)),
    ("cgm_reference_frame_protect", (1,)),
    ("cgm_surface_lifetime", (1,)),
    ("cgm_av_master_clock", (1,)),
    ("cgm_reconnect_input_clear", (1,)),
    ("cgm_jitter_buffer_adaptive", (1,)),
    ("cgm_input_decode_pipeline", (1,)),
    ("load_cloudgame", (1,)),
    ("decode_cloudgame", (1,)),
    ("present_cloudgame", (1,)),
    ("validate_cloudgame", (1,)),
    ("metrics_cloudgame", (1,)),
    ("audit_cloudgame", (1,)),
    ("fallback_cloudgame", (1,)),
    ("determinism_cloudgame", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
