"""ADDENDUM runner (Claude, 2026-11-24): GPU 1 (RTX 3090) failed in hardware during the registered tests ("CUDA error:
unspecified launch failure"; kernel NVRM assertions). The author allowed both GPUs on 2026-11-23. This wrapper runs the
registered, unmodified queue of a test script on GPU 0 (RTX 4090), or on CPU when no CUDA context can be created, for the units GPU 1 did not finish, after a device check:
  check          re-run finished GPU-1 units on GPU 0 into a scratch folder and compare the four probe counts
  queue MOD W N  the registered queue of module MOD with only the GPU-index assertion relaxed (every record keeps gpu_name)
"""
import importlib, json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "")
if os.environ["CUDA_VISIBLE_DEVICES"] == "":       # 2026-11-24: the faulted GPU 1 blocks every new CUDA context ("Reset required"), so CPU
    import torch; assert not torch.cuda.is_available(); torch.cuda.get_device_name = lambda i=0: "cpu (GPU 1 fault, see ADDENDUM)"
    _to, _load = torch.nn.Module.to, torch.load                   # the audited builders hard-code "cuda:0"; map it to the CPU, nothing else changes
    torch.nn.Module.to = lambda self, *a, **k: _to(self, *["cpu" if isinstance(x, str) and x.startswith("cuda") else x for x in a], **k)
    torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})
import v4n_wall_goalmap_claude_20261123 as GM
GM.W2.gpu1 = lambda: None

if sys.argv[1] == "check":
    tmp = Path(tempfile.mkdtemp()); out = []
    for d, a, p, s in (("c010", "bl8_none", "human_bc", 1003), ("c002", "bl8_inferred", "cold_ppo", 1010), ("c010", "bl8_none", "human_legal_uniform", 1020)):
        ref = json.loads((GM.OUT / d / a / p / f"seed{s}.json").read_text()); got = GM.unit(d, a, p, s, None, tmp)
        out.append(dict(unit=[d, a, p, s], gpu1=[ref[k] for k in GM.KEYS], other=[got[k] for k in GM.KEYS], gpu1_name=ref["gpu_name"], other_name=got["gpu_name"],
                        contact_gpu1=[round(ref[k + "_contact"], 4) for k in GM.KEYS], contact_other=[round(got[k + "_contact"], 4) for k in GM.KEYS]))
        print(out[-1], flush=True)
    (GM.OUT / "DEVICE_CHECK.json").write_text(json.dumps(out, indent=1) + "\n")
else:
    importlib.import_module(sys.argv[2]).queue(int(sys.argv[3]), int(sys.argv[4]))
