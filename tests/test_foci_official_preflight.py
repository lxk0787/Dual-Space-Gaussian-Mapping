import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('foci_gate',Path(__file__).parents[1]/'scripts/preflight-foci-official.py')
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)


def test_solver_presence_or_process_success_is_not_solver_success():
    assert not gate.validated_probe('loaded libcasadi_linsol_ma27.so',0)[0]
    assert not gate.validated_probe('FOCI_MA27_PROBE={"success":false,"solution":1,"status":"Invalid_Option"}',0)[0]
    assert not gate.validated_probe('FOCI_MA27_PROBE={"success":true,"solution":0}',0)[0]
    assert not gate.validated_probe('FOCI_MA27_PROBE={"success":true,"solution":1}',1)[0]
    assert gate.validated_probe('FOCI_MA27_PROBE={"success":true,"solution":1}',0)[0]
