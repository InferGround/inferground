from testkit.launch import ERROR_MARK, TOOL_COMMS


def test_cuda_status_names_are_not_server_errors():
    assert not ERROR_MARK.search("rank 0: creating or exporting the allocation failed: CUDA error code=800(b'CUDA_ERROR_NOT_PERMITTED')")
    assert ERROR_MARK.search("(EngineCore_DP0 pid=1) ERROR 12-21 15:00:53 [core.py:1] EngineCore failed to start.")
    assert ERROR_MARK.search("Traceback (most recent call last):")


def test_compiler_helpers_are_not_long_lived_children():
    for c in ("nvcc", "cicc", "ptxas", "sh"):
        assert c in TOOL_COMMS
    assert "python3" not in TOOL_COMMS and "VLLM::Worker_DP" not in TOOL_COMMS
