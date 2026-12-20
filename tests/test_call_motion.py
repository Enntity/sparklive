# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

cv = pytest.importorskip("cv2")
from tools.check_call_motion import audit, read_pairs  # noqa: E402


def _scene(dx):
    # A textured subject whose entire pose displaces by dx (at 512px).
    base = np.random.default_rng(7).integers(0, 255, (256, 256), dtype=np.uint8)
    return np.roll(cv.GaussianBlur(base, (5, 5), 1), dx // 2, axis=1)


@pytest.mark.parametrize("cut", [3, 6, 8])
def test_pose_jump_at_speech_entry_exit_or_return_to_rest(cut):
    pairs = [(40*i, 3 <= i < 6, _scene(2*i + 24*(i >= cut))) for i in range(10)]
    assert audit(pairs, 8) == [cut]


def test_even_motion_across_speech_boundary(tmp_path):
    stem = tmp_path / "call"
    with stem.with_suffix(".mjpg").open("wb") as stream, stem.with_suffix(".csv").open("w") as log:
        for i in range(10):
            ok, jpg = cv.imencode(".jpg", _scene(2*i))
            assert ok
            speaking = int(3 <= i < 6)
            log.write(f"{40*i},{i},{speaking},{3528*speaking},{len(jpg)}\n")
            stream.write(jpg.tobytes())
    assert audit(read_pairs(stem), 8) == []
    with stem.with_suffix(".csv").open("a") as log:
        log.write("440,11,0,0,0\n")
    with pytest.raises(ValueError, match="Sequence discontinuity"):
        audit(read_pairs(stem), 8)


def test_no_false_pass_with_idle_only_or_partial_audio(tmp_path):
    with pytest.raises(ValueError, match="Need both"):
        audit([(40*i, False, _scene(2*i)) for i in range(3)], 8)
    stem = tmp_path / "call"
    stem.with_suffix(".csv").write_text("40,0,1,3526,0\n")
    stem.with_suffix(".mjpg").write_bytes(b"")
    with pytest.raises(ValueError, match="speech pair"):
        list(read_pairs(stem))
