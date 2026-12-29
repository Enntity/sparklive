# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

cv = pytest.importorskip("cv2")
from tools.check_call_motion import audit, flow, read_pairs  # noqa: E402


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


def test_settle_reduces_a_pose_jump_and_expires_after_three_slices():
    from gateway.settle import settle_slice

    def portrait(dx):
        return cv.cvtColor(cv.resize(_scene(dx), (512, 512)), cv.COLOR_GRAY2RGB)

    last = portrait(0)
    carry = None
    original = np.stack([portrait(18)] * 3)
    previous = last
    for k in range(3):
        result, carry = settle_slice(last if k == 0 else None, carry, original)
        assert result is not original
        for f in result:
            assert flow(previous[::2, ::2, 0], f[::2, ::2, 0]) < 6
            previous = f
    assert carry is None
    assert np.array_equal(original[0], portrait(18))
    assert settle_slice(None, carry, original)[0] is original
    assert settle_slice(original[-1], None, original)[0] is original


def test_settle_skips_untrackable_and_unrelated_scenes():
    from gateway.settle import settle_slice

    frames = np.zeros((3, 512, 512, 3), dtype=np.uint8)
    assert settle_slice(frames[0], None, frames)[0] is frames
    prev = np.random.default_rng(42).integers(0, 255, (512, 512, 3), dtype=np.uint8)
    assert settle_slice(prev, None, frames)[0] is frames


def test_one_nod_and_speech_cannot_hide_a_frozen_listener():
    still = _scene(0)
    pairs = [(40*i, i < 12, _scene(2*i) if i < 12 else still) for i in range(145)]
    for i in range(12, 36):  # return from speech
        pairs[i] = (40*i, False, _scene(34-i))
    for i in range(60, 84):  # one movement during an otherwise frozen idle
        pairs[i] = (40*i, False, _scene(min(i-60, 84-i)*2))
    with pytest.raises(ValueError, match="static portrait"):
        audit(pairs, 8)
    assert audit(pairs, 8, idle_floor=0) == []


def test_gentle_listening_passes_with_a_still_return():
    scenes = [_scene(i*2) for i in range(13)]
    pairs = [(40*i, i < 12, scenes[0 if i < 36 else abs(i % 24 - 12)]) for i in range(145)]
    assert audit(pairs, 8) == []


@pytest.mark.parametrize("jump", [0, 1, 2])
def test_onset_handles_delayed_snap_without_losing_frames(jump):
    from gateway.settle import align_onset

    last = cv.cvtColor(cv.resize(_scene(0), (512, 512)), cv.COLOR_GRAY2RGB)
    target = np.roll(last, 18, axis=1)
    frames = np.stack([last]*jump + [target]*(16-jump))
    frames.setflags(write=False)
    result = align_onset(last, frames)
    assert result.shape == frames.shape
    assert np.array_equal(result[:jump], frames[:jump])
    assert np.array_equal(result[jump+9:], frames[jump+9:])
    prev = last
    for f in result:
        assert flow(prev[::2, ::2, 0], f[::2, ::2, 0]) < 6
        prev = f


def test_onset_leaves_normal_speech_and_truncated_openings_alone():
    from gateway.settle import align_onset

    last = cv.cvtColor(cv.resize(_scene(0), (512, 512)), cv.COLOR_GRAY2RGB)
    frames = np.stack([np.roll(last, 2*i, axis=1) for i in range(16)])
    frames[:, 300:340, 200:300] = 0
    assert align_onset(last, frames) is frames
    short = frames[8:]
    assert align_onset(last, short) is short
    assert align_onset(None, frames) is frames



def test_stalled_synthesis_is_visible_even_with_motion_on_both_sides():
    scenes = [_scene(i*2) for i in range(12)]
    pairs = [(40*i, 8 <= i < 34, scenes[min(i, 11) if i < 34 else max(0, 45-i)]) for i in range(46)]
    with pytest.raises(ValueError, match="Near-static speech from frame 12"):
        audit(pairs, 8)
    assert audit(pairs, 8, frozen_frames=0) == []


@pytest.mark.parametrize("side", [512, 1024])
def test_progressive_onset_matches_whole_correction(side):
    from gateway.settle import align_head, align_onset, settle_slice

    last = cv.cvtColor(cv.resize(_scene(0), (side, side)), cv.COLOR_GRAY2RGB)
    frames = np.stack([last] * 2 + [np.roll(last, 18 * side // 512, axis=1)] * 9)
    head, carry = align_head(last, frames[:3], len(frames))
    assert carry is not None
    middle, carry = settle_slice(None, carry, frames[3:7])
    tail, carry = settle_slice(None, carry, frames[7:])
    assert carry is None
    assert np.array_equal(np.concatenate([head, middle, tail]), align_onset(last, frames))


@pytest.mark.parametrize("side", [512, 1024])
def test_release_softens_local_expression_without_holding_a_frame(side):
    from gateway.settle import release_expression
    prev = cv.cvtColor(cv.resize(_scene(0), (side, side)), cv.COLOR_GRAY2RGB)
    frames = np.repeat(prev[None], 5, axis=0)
    frames[:, side//2:3*side//4, side//3:2*side//3] //= 2
    original = frames.copy()
    result = release_expression(prev, frames)
    np.testing.assert_array_equal(original, frames)
    np.testing.assert_array_equal(original[3:], result[3:])
    change = [np.abs(im.astype(float) - prev).mean() for im in result]
    assert 0 < change[0] < change[1] < change[2] < change[3]
    assert change[0] < change[3] / 2
    unrelated = np.zeros_like(frames)
    assert release_expression(prev, unrelated) is unrelated


def test_dense_pose_recovers_tilt_without_matching_a_different_subject():
    from gateway.settle import _dense_pose

    src = cv.GaussianBlur(_scene(0), (13, 13), 3)
    tilted = cv.warpAffine(src, cv.getRotationMatrix2D((128, 130), 12, 1), src.shape,
                           borderMode=cv.BORDER_REFLECT)
    field = _dense_pose(src, tilted)
    assert field is not None
    assert _dense_pose(src, np.flipud(src).copy()) is None
    assert _dense_pose(src, src) is None


@pytest.mark.parametrize("side", [512, 1024])
def test_short_final_speech_block_has_continuous_pose_and_no_extra_frames(side):
    from gateway.settle import align_continuation, settle_slice

    last = cv.cvtColor(cv.resize(_scene(0), (side, side)), cv.COLOR_GRAY2RGB)
    frames = np.stack([np.roll(last, 18 * side // 512, axis=1)] * 9)
    frames.setflags(write=False)
    head, carry = align_continuation(last, frames[:3], 9)
    assert carry is not None
    tail, carry = settle_slice(None, carry, frames[3:])
    assert carry is None
    joined = np.concatenate((head, tail))
    assert joined.shape == frames.shape
    assert np.abs(joined[0].astype(float) - last).mean() < np.abs(frames[0].astype(float) - last).mean()
    assert align_continuation(frames[0], frames, 9)[0] is frames
    assert align_continuation(last, frames, 8)[0] is frames


def test_onset_softens_pose_but_keeps_the_new_articulation():
    from gateway.settle import release_expression

    prev = np.full((512, 512, 3), 140, np.uint8)
    frames = np.full((4, 512, 512, 3), 128, np.uint8)
    frames[:, 304:326, 216:286] = 40
    frames.setflags(write=False)
    result = release_expression(prev, frames, onset=True)
    assert 140 > result[0, 160, 240, 0] > result[1, 160, 240, 0] > result[2, 160, 240, 0] > 128
    assert np.all(result[:, 315, 250, :] == 40)
    np.testing.assert_array_equal(result[3], frames[3])


@pytest.mark.parametrize("side", [512, 1024])
def test_delayed_onset_only_corrects_the_unplayed_jump(side):
    from gateway.settle import align_delayed_onset, settle_slice

    last = cv.cvtColor(cv.resize(_scene(0), (side, side)), cv.COLOR_GRAY2RGB)
    frames = np.stack([last] * 2 + [np.roll(last, 18 * side // 512, axis=1)] * 12)
    frames.setflags(write=False)
    front, carry = align_delayed_onset(last, frames[:4], len(frames))
    assert carry is not None
    assert np.array_equal(front[:2], frames[:2])
    assert cv.absdiff(front[2], last).mean() < cv.absdiff(frames[2], last).mean()
    rest, carry = settle_slice(None, carry, frames[4:])
    assert carry is None
    assert np.array_equal(rest[-3:], frames[-3:])
    assert align_delayed_onset(last, frames, 8)[0] is frames
    still = frames[:2]
    assert align_delayed_onset(last, still, 21)[0] is still


@pytest.mark.parametrize("side", [512, 1024])
def test_trajectory_carries_motion_without_borrowing_another_frame(side):
    from gateway.trajectory import join

    def image(dx):
        return cv.cvtColor(cv.resize(_scene(dx), (side, side)), cv.COLOR_GRAY2RGB)
    before, last = image(-4), image(0)
    incoming = np.stack([image(16+i*2) for i in range(13)])
    incoming.setflags(write=False)
    full, state = join(before, last, incoming)
    assert state is None and full is not incoming
    # A four-pixel movement should continue through the cut, not reset to zero.
    first_step = flow(last[::side//256, ::side//256, 0], full[0, ::side//256, ::side//256, 0])
    assert 1 < first_step < 7
    assert np.array_equal(full[8:], incoming[8:])
    head, state = join(before, last, incoming[:3])
    assert state is not None
    other = np.zeros((2, 512 if side == 1024 else 1024, 512 if side == 1024 else 1024, 3), np.uint8)
    unchanged, reset = join(None, None, other, state)
    assert unchanged is other and reset is None
    tail, state = join(None, None, incoming[3:], state)
    assert state is None
    assert np.array_equal(np.concatenate((head, tail)), full)
    same = np.stack([image(4), image(8)])
    assert join(before, last, same)[0] is same
    unrelated = np.zeros_like(same)
    assert join(before, last, unrelated)[0] is unrelated


@pytest.mark.parametrize("side", [512, 1024])
@pytest.mark.parametrize("step", [0, 1, 2])
def test_speech_entry_registers_the_actual_break_and_carries_into_tail(side, step):
    from gateway.trajectory import join, join_speech

    if not hasattr(cv, "DISOpticalFlow_create"):
        pytest.skip("requires OpenCV DIS tracking")
    # A delayed switch to a different pose, with a torso moving independently
    # of the face. Keep a bright first phoneme visible against a dark jaw.
    portrait = cv.resize(_scene(0), (512, 512))
    portrait[274:348, 171:341] = 28
    portrait[385:, 220:268] = 10
    def rgb(frame):
        return cv.cvtColor(cv.resize(frame, (side, side)), cv.COLOR_GRAY2RGB)
    last = rgb(portrait)
    incoming = np.roll(portrait, 14, axis=1)
    incoming[380:] = np.roll(portrait[380:], -19, axis=1)
    incoming[303:320, 234:289] = 251
    frames = np.stack([last] * step + [rgb(incoming)] * (14 - step))
    frames.setflags(write=False)
    head, state = join_speech(last, last, frames[:3])
    assert state is not None
    assert np.array_equal(head[:step], frames[:step])
    tail, state = join(None, None, frames[3:], state)
    assert state is None
    result = np.concatenate([head, tail])
    full, _ = join_speech(last, last, frames)
    assert np.array_equal(result, full)
    assert np.array_equal(result[step+8:], frames[step+8:])
    scaled = cv.resize(result[step], (512, 512))
    assert scaled[310, 255, 0] >= 245
    for region in (np.s_[40:245, 89:427], np.s_[394:480, 192:302]):
        after = cv.absdiff(scaled[..., 0], portrait)[region].mean()
        before = cv.absdiff(incoming, portrait)[region].mean()
        assert after < .65 * before


def test_speech_entry_leaves_still_and_unrelated_pictures_alone():
    from gateway.trajectory import join_speech

    last = cv.cvtColor(cv.resize(_scene(0), (512, 512)), cv.COLOR_GRAY2RGB)
    for frames in (np.stack([last] * 3), np.zeros((3, 512, 512, 3), np.uint8)):
        result, carry = join_speech(last, last, frames)
        assert result is frames and carry is None
