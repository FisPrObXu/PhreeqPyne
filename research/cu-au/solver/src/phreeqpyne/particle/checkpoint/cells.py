"""Strictly pinned persistent PhreeqcRM cells."""
import base64
import ctypes

from ..runtime import sha, runtime_dir

BASE = runtime_dir()
BRIDGE = "aa2cb694cd35f2d8c72275c7141d7486605f696aa91b0615e73183f5215aa3f0"
RM = "b8e018d4ce32b62cee386b7db308b51ef3387b4eedbd961a45c6776b6eb8eb9a"
ROWS = ("shell_rows bulk_rows fluid_rows flux_rows timeline_rows step_log rejection_rows "
        "release_rows release_step_rows morphology_rows closure_rows step_conservation_rows "
        "step_conservation_region_rows cumulative_global_audit_rows step_conservation_rejected_rows").split()
MAXIMA = ("max_abs_face_bulk","max_abs_face_audit","max_release_resid","max_release_water_resid")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Cells:
    def __init__(self):
        rm = BASE / "PhreeqcRM.dll"
        sha(rm, RM)
        path = BASE/"rm_cell_checkpoint.dll"
        sha(path, BRIDGE)
        self.rm = ctypes.CDLL(str(rm))
        self.lib = ctypes.CDLL(str(path))
        self.save = self.lib.pyneral_save_cell
        self.load = self.lib.pyneral_load_cell
        for func in (self.save,self.load):
            func.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
            func.restype = ctypes.c_int

    def read(self, chemistry):
        require(chemistry.threads==1 and chemistry.mode=="persistent" and
                not chemistry._api.is_mpi_build, "unsupported chemistry")
        result = {}
        buf = ctypes.create_string_buffer(1024*1024)
        for key in sorted(chemistry._loaded):
            result_size = self.save(chemistry._engines[key].rm_id, buf, len(buf))
            require(result_size > 0, f"unsaved cell {key} ({result_size})")
            result[key] = base64.b64encode(buf[:result_size]).decode("ascii")
        require(result, "no persistent domains")
        return result

    def write(self, chemistry, cells):
        require(set(cells)==chemistry._loaded, "domain mismatch")
        for key, text in cells.items():
            buf = base64.b64decode(text, validate=True)
            rc = self.load(chemistry._engines[key].rm_id,buf,len(buf))
            require(rc==0, f"unrestored cell {key} ({rc})")
        require(self.read(chemistry)==cells,"RM cells did not round-trip")


def require_accepted(state):
    model = state["model"]
    ctrl = state["dt_ctrl"]
    step = state["step_index"]
    require(step==len(state["step_log"])>0 and ctrl["entries"][-1]["event"]=="accept"
            and ctrl["entries"][-1]["time_s"]==model.time_s
            and model._v3_precomputed is None and model._v3_warm_x is None,"speculative boundary")
    require(all(r["step_conservation_v6_passed"] for r in state["step_log"]) and
            all(r["checkpoint_rollback_equal"] for r in state["rejection_rows"]),"failed gate")


def check_legacy_window(*, workers, hours):
    """Scope of the archived pre-rolling d4 checkpoint comparison only."""
    require(workers == 1 and 0 < hours <= 96, "single-worker d4 maximum")
