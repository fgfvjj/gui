#!/usr/bin/env python3
"""
GROMACS MD Pipeline — Web UI v3
Run:  python gmx_web3.py [--port 8080]
"""

import os, sys, re, glob, json, shutil, shlex, uuid, threading, subprocess, queue, time, tempfile
from pathlib import Path
from datetime import datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from collections import defaultdict

class _NpEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalar/array types."""
    def default(self, obj):
        try:
            import numpy as np
            if isinstance(obj, np.integer): return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
        except ImportError:
            pass
        return super().default(obj)

SKIP_RESIDUES = {
    "HOH","WAT","TIP","TIP3","SOL","NA","CL","K","MG","CA","ZN",
    "FE","MN","CU","NI","CO","ION","NA+","CL-","NA1","CL1","EDO",
    "GOL","DMS","ACT","PO4","SO4","MPD"
}

# Well-known biochemical cofactors / prosthetic groups — always pre-classified
# as Cofactor so the first *unknown* molecule becomes the Ligand automatically.
KNOWN_COFACTORS = {
    "NAD","NADH","NAP","NAPH","NDP","NHD","NHE",          # nicotinamide
    "FAD","FADH","FMN","FMNH","RBF",                       # flavins
    "HEM","HEME","HEC","HEB","HEA","HEO","FE2","FE3",      # heme
    "FES","SF4","F3S","CLF",                               # Fe-S clusters
    "COA","ACOA","SCOA",                                   # CoA
    "ATP","ADP","AMP","GTP","GDP","GMP","CTP","CDP",       # nucleotides
    "UTP","UDP","ANP","ACP","AGS",                         # nucleotides cont.
    "PLP","PMP","TPP","TDP","TMP","BTN",                   # vitamins
    "UQ","UBQ","MQ","MQH","PQQ","MGD",                     # quinones
    "SAM","SAH","ACO","COB","B12",                         # misc cofactors
}

def _classify_hetatm_residues(pdb_file):
    """Return (ligand_list, cofactor_list) by order of first HETATM appearance."""
    seen = []
    try:
        with open(pdb_file) as f:
            for line in f:
                if line.startswith("HETATM"):
                    rn = line[17:20].strip().upper()
                    if rn not in SKIP_RESIDUES and rn not in seen:
                        seen.append(rn)
    except Exception:
        pass
    ligs = [r for r in seen if r not in KNOWN_COFACTORS]
    cofs = [r for r in seen if r in KNOWN_COFACTORS]
    return ligs, cofs


PKA = {"ASP":3.65,"GLU":4.25,"HIS":6.50,"LYS":10.53,"CYS":8.30}
_ELEMENT_ELECTRONS = {
    'H':1,'C':6,'N':7,'O':8,'S':16,'P':15,'F':9,'CL':17,'BR':35,'I':53,
    'FE':26,'ZN':30,'MG':12,'CA':20,'NA':11,'K':19,'CU':29,'MN':25,
    'NI':28,'CO':27,'SE':34,'SI':14,'B':5,
}
FF_LEAPRC = {
    "amber94":"oldff/leaprc.ff94","amber96":"oldff/leaprc.ff96",
    "amber99":"oldff/leaprc.ff99","amber99sb":"oldff/leaprc.ff99SB",
    "amber99sb-ildn":"oldff/leaprc.ff99SB","amber03":"oldff/leaprc.ff03",
    "ambergs":"oldff/leaprc.ff99","amber14sb":"leaprc.protein.ff14SB",
    "amber19sb":"leaprc.protein.ff19SB",
}
WATER_BOX = {
    "tip3p":"spc216.gro","spc":"spc216.gro","spce":"spc216.gro",
    "tip4p":"tip4p.gro","opc":None,"opc3":None,
}
WATER_PDB2GMX = {
    "tip3p":"tip3p","spc":"spc","spce":"spce",
    "tip4p":"tip4p","opc":"opc","opc3":"opc3",
}
OPC_CUSTOM_BOX = "opc_equil.gro"
CHARMM_FORCEFIELD = "charmm36-feb2026_cgenff-5.0"
CHARMM_INSTALL_ROOT = os.path.expanduser("~/.local/share/gmx_charmm_ligand")
CHARMM_FF_DIR = os.path.join(CHARMM_INSTALL_ROOT, "forcefields", f"{CHARMM_FORCEFIELD}.ff")

PIPELINE_STEPS = [
    ("split",     "Split PDB"),
    ("param_lig", "Parameterise Ligand"),
    ("tleap",     "tleap"),
    ("parmed",    "parmed → GROMACS"),
    ("gro_files", "Create .gro files"),
    ("pdb2gmx",   "pdb2gmx (protein)"),
    ("topology",  "Assemble topology"),
    ("complex",   "Build complex.gro"),
    ("mdp",       "Write MDP files"),
    ("solvate",   "Box + Solvate + Ions"),
    ("em",        "Energy Minimisation"),
    ("nvt",       "NVT Equilibration"),
    ("npt",       "NPT Equilibration"),
    ("md",        "Production MD"),
    ("pbc",       "PBC Correction"),
]

# ──────────────────────────────────────────
#  JOB STORE
# ──────────────────────────────────────────
jobs: dict = {}
jobs_lock  = threading.Lock()

def new_job():
    jid = str(uuid.uuid4())[:8]
    with jobs_lock:
        jobs[jid] = {
            "status":"running","log":[],"result":None,
            "proc":None,"cancelled":False,
            "confirmation":None,"decision":None,
            "progress":(0,1,""),
            "step_states":{s:"pending" for s,_ in PIPELINE_STEPS},
        }
    return jid

def job_log(jid, tag, msg):
    ts = datetime.now().strftime("%H:%M:%S")
    mirror = None
    with jobs_lock:
        if jid in jobs:
            jobs[jid]["log"].append({"tag":tag,"msg":f"[{ts}]  {msg}"})
            mirror = jobs[jid].get("_mirror")
    if mirror:
        job_log(mirror, tag, msg)

def job_progress(jid, step, total, label):
    with jobs_lock:
        if jid in jobs:
            jobs[jid]["progress"] = (step, total, label)

def job_step(jid, sid, state):
    with jobs_lock:
        if jid in jobs:
            jobs[jid]["step_states"][sid] = state

def job_done(jid, result=None, error=None):
    with jobs_lock:
        jobs[jid]["status"] = "error" if error else "done"
        if error:
            jobs[jid]["log"].append({"tag":"error","msg":f"[ERROR] {error}"})
        jobs[jid]["result"] = result

def job_cancel(jid):
    with jobs_lock:
        if jid not in jobs: return
        jobs[jid]["cancelled"] = True
        proc = jobs[jid].get("proc")
    if proc:
        try: proc.kill()
        except: pass

def job_set_proc(jid, proc):
    with jobs_lock:
        if jid in jobs: jobs[jid]["proc"] = proc

def job_is_cancelled(jid):
    with jobs_lock:
        return jobs.get(jid,{}).get("cancelled",False)

def job_wait_for_decision(jid, desc, issues):
    """Pause a visible job until the user approves or stops after a warning."""
    with jobs_lock:
        if jid not in jobs:
            return False
        visible_jid = jobs[jid].get("_mirror") or jid
        if visible_jid not in jobs:
            return False
        request = {
            "id": str(uuid.uuid4())[:8],
            "description": desc,
            "issues": list(issues)[-8:],
        }
        jobs[visible_jid]["confirmation"] = request
        jobs[visible_jid]["decision"] = None
    while True:
        with jobs_lock:
            local_cancelled = jobs.get(jid, {}).get("cancelled", True)
            visible = jobs.get(visible_jid, {})
            visible_cancelled = visible.get("cancelled", True)
            decision = visible.get("decision")
            if decision is not None:
                visible["confirmation"] = None
                visible["decision"] = None
                return bool(decision)
            if local_cancelled or visible_cancelled:
                visible["confirmation"] = None
                visible["decision"] = None
                return False
        time.sleep(0.2)

def job_decide(jid, proceed):
    with jobs_lock:
        job = jobs.get(jid)
        if not job or not job.get("confirmation"):
            return False
        job["decision"] = bool(proceed)
        return True

def snap(jid):
    with jobs_lock:
        j = jobs.get(jid)
        if not j: return None
        return {
            "status":j["status"],"log":list(j["log"]),
            "result":j["result"],"progress":list(j["progress"]),
            "step_states":dict(j["step_states"]),
            "confirmation":dict(j["confirmation"]) if j.get("confirmation") else None,
        }

# ──────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────
# ──────────────────────────────────────────
#  ERROR MAPPINGS & IGNORE HELPER
# ──────────────────────────────────────────
ERROR_MAPPINGS = {
    "ff_mismatch": ["force field mismatch", "not found in force field", "unrecognized atom type", "unrecognized residue"],
    "missing_h": ["missing hydrogen", "incomplete residue", "missing atom"],
    "non_standard_res": ["not found in residue topology database", "residue not found"],
    "clashing_solvation": ["overlapping", "closer than", "clash"],
    "not_neutral": ["non-zero total charge", "net charge remains"],
    "em_failure": ["minimization has not converged", "converge to Fmax"],
    "small_box": ["box too small", "interacts with its own image"],
    "disulfide_missing": ["disulfide", "cysteine", "S-S"],
    "wrong_protonation": ["protonation", "titratable"],
    "water_mismatch": ["water model mismatch", "incompatible water model"],
    "large_energy_em": ["potential energy is very large", "large energy"],
    "posre_missing": ["posre.itp", "position restraint file"],
    "insufficient_ions": ["ion concentration", "salt concentration"],
    "atom_count_mismatch": ["number of coordinates in coordinate file does not match topology"],
    "cutoff_mismatch": ["cut-off distance inconsistent", "pme settings mismatch"],
    "ligand_charges_missing": ["partial charge", "no charges assigned"],
    "crystal_waters": ["crystal water", "heteroatom water"],
    "unusual_bonds": ["unusually bonded", "long bond", "bond length"],
    "chain_breaks": ["chain break", "missing residue"],
    "velocity_temp_mismatch": ["velocity distribution", "temperature mismatch"],
    "duplicate_atoms": ["duplicate atom"],
    "altloc_unresolved": ["alternative conformation", "ALTLOC"],
    "asymmetric_box": ["asymmetric unit"],
    "remark_records": ["REMARK records", "non-ATOM records found"],
    "unused_include": ["unused include", "unresolved include"],
    "minor_bond_length": ["bond length deviation"]
}

def should_ignore_issue(issue_text, ignored_ids):
    if not ignored_ids:
        return False
    issue_lower = issue_text.lower()
    for err_id in ignored_ids:
        keywords = ERROR_MAPPINGS.get(err_id, [])
        for kw in keywords:
            if kw.lower() in issue_lower:
                return True
    return False

def detect_hetatm_residues(pdb_file):
    ligs, cofs = _classify_hetatm_residues(pdb_file)
    return ligs + cofs   # ligands first, then known cofactors

def detect_pdb_charge(pdb_path):
    total = 0
    try:
        with open(pdb_path) as f:
            for line in f:
                if not (line.startswith("ATOM") or line.startswith("HETATM")): continue
                elem = line[76:78].strip().upper() if len(line) > 76 else ""
                if not elem:
                    raw = line[12:14].strip().upper()
                    elem = raw.lstrip("0123456789")[:2]
                total += _ELEMENT_ELECTRONS.get(elem, _ELEMENT_ELECTRONS.get(elem[:1], 6))
    except Exception:
        return 0, 0
    if total % 2 == 0: return 0, total
    for delta in range(1, 5):
        for sign in (-1, +1):
            q = sign * delta
            if (total + q) % 2 == 0: return q, total
    return 0, total

def steps_to_time(steps, dt=0.002):
    ps = steps * dt
    ns = ps / 1000.0
    if ns >= 1.0:
        return f"{ns:.3g} ns"
    elif ps >= 1.0:
        return f"{ps:.3g} ps"
    else:
        return f"{ps:.4f} ps"

def ph_to_pdb2gmx_flags(ph):
    flags = []
    if ph < PKA["ASP"]: flags.append("-asp")
    if ph < PKA["GLU"]: flags.append("-glu")
    if ph > PKA["LYS"]: flags.append("-lys")
    return " ".join(flags)

def parse_xvg(filepath):
    title, xlabel, ylabel = "", "", ""
    ylabels, rows = [], []
    try:
        with open(filepath, errors='replace') as f:
            for line in f:
                line = line.rstrip()
                if line.startswith("#"): continue
                if line.startswith("@"):
                    m = re.search(r'@ title "(.+)"', line);    title  = m.group(1) if m else title
                    m = re.search(r'@ xaxis  label "(.+)"', line); xlabel = m.group(1) if m else xlabel
                    m = re.search(r'@ yaxis  label "(.+)"', line); ylabel = m.group(1) if m else ylabel
                    m = re.search(r's[0-9]+ legend "(.+)"', line)
                    if m: ylabels.append(m.group(1))
                    continue
                try:
                    vals = [float(x) for x in line.split()]
                    if vals: rows.append(vals)
                except ValueError:
                    continue
    except Exception:
        pass
    if not ylabels: ylabels = [ylabel] if ylabel else ["Value"]
    if not rows: return title, xlabel, ylabels, []
    ncols = len(rows[0])
    data = [[r[i] for r in rows if i < len(r)] for i in range(ncols)]
    return title, xlabel, ylabels, data

# ── DSSP plot: imported from DSSP.py (same directory) ──────────────────
try:
    import importlib.util as _ilu, os as _os
    _dssp_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'DSSP.py')
    _spec = _ilu.spec_from_file_location('DSSP', _dssp_path)
    _dssp_mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_dssp_mod)
    _plot_dssp_stacked = _dssp_mod.plot_dssp_stacked
except Exception as _e:
    def _plot_dssp_stacked(*a, **kw): return None  # graceful fallback

def detect_cuda_version():
    """Return (version_str_or_None, has_cuda_bool)."""
    for cmd in ["nvcc --version", "nvidia-smi"]:
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5)
            out = r.stdout + r.stderr
            m = re.search(r'[Cc][Uu][Dd][Aa][^\d]*(\d+\.\d+)', out)
            if m: return m.group(1), True
        except Exception:
            pass
    for vpath in ["/usr/local/cuda/version.txt", "/usr/local/cuda/version.json"]:
        try:
            txt = open(vpath).read()
            m = re.search(r'\d+\.\d+\.\d+', txt)
            if m: return m.group(0), True
        except Exception:
            pass
    return None, False

# Detect once at import time (fast, non-blocking)
_AUTO_CUDA_VER, _AUTO_HAS_CUDA = detect_cuda_version()

def detect_gpus():
    """Return list of GPU info dicts."""
    gpus = []
    try:
        r = subprocess.run(
            "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits",
            shell=True, capture_output=True, text=True, timeout=5)
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"id": parts[0], "name": parts[1], "vram_mb": parts[2]})
    except Exception:
        pass
    return gpus

def build_mdrun_cmd(base_cmd, cfg):
    nt     = int(cfg.get("cpu_threads", 0))
    # use_gpu: True = force GPU, False = force CPU, None/absent = auto-detect
    use_gpu = cfg.get("use_gpu", None)
    if use_gpu is None:
        use_gpu = _AUTO_HAS_CUDA   # auto: use GPU when CUDA detected
    gpu_id = str(cfg.get("gpu_id", "0"))
    extra = ""
    if nt > 0: extra += f" -ntomp {nt}"
    if use_gpu: extra += f" -ntmpi 1 -gpu_id {gpu_id}"
    return base_cmd + extra

def _build_gpu_flags():
    if not _AUTO_HAS_CUDA: return ""
    return " -nb gpu -ntmpi 1 -ntomp 4 -gpu_id 0"

# ──────────────────────────────────────────
#  GROMACS VERSION
# ──────────────────────────────────────────
def detect_gmx_version():
    """Return GROMACS version string, e.g. '2024.1', or None."""
    try:
        r = subprocess.run(["gmx", "--version"],
                           capture_output=True, text=True, timeout=10)
        out = r.stdout + r.stderr
        m = re.search(r'GROMACS version:\s*(\S+)', out)
        if m: return m.group(1)
        m = re.search(r'GROMACS[^\d]*([\d.]+)', out)
        if m: return m.group(1)
    except Exception:
        pass
    return None

_GMX_VERSION = detect_gmx_version()

# ──────────────────────────────────────────
#  FOLDER SCAN HELPER
# ──────────────────────────────────────────
def scan_prepped_folders(parent_dir):
    """Return subdirs that have ionized.gro + topol.top (ready for EM→MD)."""
    results = []
    required = ["ionized.gro", "topol.top"]
    mdp_files = ["em.mdp", "nvt.mdp", "npt.mdp", "md.mdp"]
    try:
        for name in sorted(os.listdir(parent_dir)):
            full = os.path.join(parent_dir, name)
            if not os.path.isdir(full): continue
            has_req  = all(os.path.exists(os.path.join(full, f)) for f in required)
            has_mdps = [f for f in mdp_files if os.path.exists(os.path.join(full, f))]
            missing_mdps = [f for f in mdp_files if f not in has_mdps]
            results.append({
                "name": name, "path": full,
                "ready": has_req,
                "ionized": os.path.join(full, "ionized.gro") if has_req else None,
                "topol":   os.path.join(full, "topol.top")   if has_req else None,
                "has_mdps": has_mdps,
                "missing_mdps": missing_mdps,
            })
    except Exception:
        pass
    return results

def scan_sim_folders(parent_dir):
    """Return sorted list of subdirs in parent_dir with PDB info + HETATM residues."""
    results = []
    try:
        for name in sorted(os.listdir(parent_dir)):
            full = os.path.join(parent_dir, name)
            if not os.path.isdir(full): continue
            pdbs = sorted(glob.glob(os.path.join(full, "*.pdb")))
            # Detect all HETATM residues (ignore water/ions) from first PDB found
            hetatm = []
            if pdbs:
                seen = []
                water_ions = {"HOH","WAT","TIP","TIP3","SOL","TIP4","TIP5",
                              "NA","CL","K","MG","CA","ZN","FE","MN","CU","NI",
                              "CO","ION","NA+","CL-","NA1","CL1","EDO","GOL",
                              "DMS","ACT","PO4","SO4","MPD"}
                try:
                    with open(pdbs[0]) as f:
                        for line in f:
                            if line.startswith("HETATM"):
                                rn = line[17:20].strip().upper()
                                if rn and rn not in water_ions and rn not in seen:
                                    seen.append(rn)
                    hetatm = seen
                except Exception:
                    pass
            results.append({"name": name, "path": full,
                             "pdbs": pdbs, "has_pdb": bool(pdbs),
                             "hetatm": hetatm})
    except Exception:
        pass
    return results

# ──────────────────────────────────────────
#  PIPELINE
# ──────────────────────────────────────────
class Pipeline:
    def __init__(self, cfg, jid):
        self.cfg = cfg
        self.jid = jid
        self._stop = False

    def stop(self): self._stop = True

    def info(self, m): job_log(self.jid, "info", m)
    def ok(self, m):   job_log(self.jid, "ok", m)
    def warn(self, m): job_log(self.jid, "warn", m)
    def hdr(self, m):  job_log(self.jid, "header", f"{'─'*52}\n  {m}\n{'─'*52}")
    def prog(self, s, t, l): job_progress(self.jid, s, t, l)
    def step(self, sid, state): job_step(self.jid, sid, state)

    def run(self, cmd, desc="", inp=None, _step_id=None, confirm_issues=False,
            maxwarn_on_approval=None, _retry=False):
        # Apply step override if one exists for this step
        if _step_id:
            ov = self.cfg.get("step_overrides", {}).get(_step_id, {})
            if ov.get("cmd"):
                cmd = ov["cmd"]
                self.info(f"[override:{_step_id}] using custom command")
            if ov.get("stdin") is not None:
                inp = ov["stdin"]
        if self._stop or job_is_cancelled(self.jid):
            raise RuntimeError("Stopped by user.")
        self.info(f">>> {desc}")
        job_log(self.jid, "cmd", f"    $ {cmd}")
        proc = subprocess.Popen(
            cmd, shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE, text=True)
        job_set_proc(self.jid, proc)
        proc.stdin.write(inp if inp else "")
        proc.stdin.close()
        out_lines = []
        issues = []
        for line in proc.stdout:
            line = line.rstrip()
            if not line: continue
            if job_is_cancelled(self.jid):
                proc.kill(); proc.wait()
                raise RuntimeError("Stopped by user.")
            s = line.strip()
            is_error = s.upper().startswith("ERROR") or "fatal error" in s.lower()
            is_warning = s.startswith("WARNING") or s.startswith("NOTE:")
            
            if is_error or is_warning:
                if should_ignore_issue(line, self.cfg.get("ignored_errors", [])):
                    job_log(self.jid, "info", f"      [IGNORED] {line}")
                else:
                    if is_error:
                        job_log(self.jid, "error", f"      {line}")
                        issues.append({"tag":"error", "msg":line})
                    else:
                        job_log(self.jid, "warn", f"      {line}")
                        issues.append({"tag":"warn", "msg":line})
            else:
                job_log(self.jid, "cmd", f"      {line}")
            out_lines.append(line)
        proc.wait()
        job_set_proc(self.jid, None)
        if proc.returncode != 0:
            full = "\n".join(out_lines)
            raw_warnings = []
            for ln in out_lines:
                s_ln = ln.strip()
                if s_ln.startswith("WARNING") or s_ln.startswith("NOTE:"):
                    if not should_ignore_issue(ln, self.cfg.get("ignored_errors", [])):
                        raw_warnings.append(ln)
            
            if "too many warnings" in full.lower():
                if len(raw_warnings) == 0:
                    if not _retry:
                        maxwarn_val = int(maxwarn_on_approval) if maxwarn_on_approval else 10
                        approved_cmd = f"{cmd} -maxwarn {maxwarn_val}"
                        self.info(f"Auto-ignoring warnings per configuration; rerunning {desc} with -maxwarn {maxwarn_val}.")
                        return self.run(approved_cmd, desc, inp=inp, _retry=True)
                    # already retried once — fall through to raise
                else:
                    warning_blocked = confirm_issues and maxwarn_on_approval
                    if warning_blocked and not _retry:
                        non_ignored_issues = [{"tag": "warn", "msg": w} for w in raw_warnings]
                        self.warn(f"Paused after {desc}: GROMACS requires approval to ignore warnings.")
                        if not job_wait_for_decision(self.jid, desc, non_ignored_issues):
                            raise RuntimeError(f"Stopped by user after reviewing warnings from: {desc}")
                        approved_cmd = f"{cmd} -maxwarn {int(maxwarn_on_approval)}"
                        self.info(f"User approved warnings; rerunning {desc} with -maxwarn {int(maxwarn_on_approval)}.")
                        return self.run(approved_cmd, desc, inp=inp, _retry=True)
            
            if confirm_issues and issues:
                self.warn("Cannot continue: preprocessing failed. Fix the red/yellow output and rerun.")
            if "antechamber" in cmd and "odd" in full.lower() and "electron" in full.lower():
                self.warn("CHARGE ERROR: odd electrons — fix Net Charge.")
            raise RuntimeError(f"Failed (exit {proc.returncode}): {cmd}")
        if confirm_issues and issues:
            self.warn(f"Paused after {desc}: review the yellow/red output before continuing.")
            if not job_wait_for_decision(self.jid, desc, issues):
                raise RuntimeError(f"Stopped by user after reviewing warnings from: {desc}")
            self.info(f"User approved continuing after review: {desc}")
        for ln in reversed(out_lines[-15:]):
            m = re.search(r'GROMACS reminds you: "(.+?)" \((.+?)\)', ln)
            if m:
                job_log(self.jid, "quote", f'  ✓ GMX: "{m.group(1)}" — {m.group(2)}')
                break
        self.ok(f"Done: {desc}")

    def _mdrun(self, base_cmd, desc, log_file, total_steps, step_type="md", _step_id=None):
        if self._stop or job_is_cancelled(self.jid): raise RuntimeError("Stopped.")
        if _step_id:
            ov = self.cfg.get("step_overrides", {}).get(_step_id, {})
            if ov.get("cmd"):
                base_cmd = ov["cmd"]
                self.info(f"[override:{_step_id}] using custom mdrun command")
        cmd = build_mdrun_cmd(base_cmd, self.cfg)
        self.info(f">>> {desc}")
        job_log(self.jid, "cmd", f"    $ {cmd}")
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, stdin=subprocess.PIPE, text=True)
        job_set_proc(self.jid, proc)
        proc.stdin.close()
        out_lines = []
        issues = []
        for line in proc.stdout:
            line = line.rstrip()
            if not line: continue
            if job_is_cancelled(self.jid): proc.kill(); proc.wait(); raise RuntimeError("Stopped.")
            s = line.strip()
            is_error = s.upper().startswith("ERROR") or "fatal error" in s.lower()
            is_warning = s.startswith("WARNING") or s.startswith("NOTE:")
            if is_error or is_warning:
                if should_ignore_issue(line, self.cfg.get("ignored_errors", [])):
                    job_log(self.jid, "info", f"      [IGNORED] {line}")
                else:
                    if is_error:
                        job_log(self.jid, "error", f"      {line}")
                        issues.append({"tag":"error", "msg":line})
                    else:
                        job_log(self.jid, "warn", f"      {line}")
                        issues.append({"tag":"warn", "msg":line})
            else:
                job_log(self.jid, "cmd", f"      {line}")
            out_lines.append(line)
            if step_type == "em":
                m = re.search(r"Step=\s*(\d+)", line)
                if m:
                    cur = int(m.group(1))
                    pct = min(100, cur / max(total_steps, 1) * 100)
                    job_progress(self.jid, int(pct), 100, f"{desc} {pct:.0f}%")
        proc.wait()
        job_set_proc(self.jid, None)
        if proc.returncode != 0: raise RuntimeError(f"Failed (exit {proc.returncode}): {cmd}")
        for ln in reversed(out_lines[-15:]):
            m = re.search(r'GROMACS reminds you: "(.+?)" \((.+?)\)', ln)
            if m:
                job_log(self.jid, "quote", f'  ✓ GMX: "{m.group(1)}" — {m.group(2)}')
                break
        self.ok(f"Done: {desc}")
        return issues

    def split_complex(self):
        self.hdr("STEP 1 — Splitting complex PDB")
        self.step("split", "running")
        c = self.cfg
        remove_water = c.get("remove_water", True)
        water_res = {"HOH","WAT","TIP","TIP3","SOL","TIP4","TIP5"}
        cofactors = c.get("cofactors", [])
        cof_names = {cf["name"] for cf in cofactors}
        with open(c["input"]) as f: lines = f.readlines()
        p_lines, l_lines = [], []
        cf_lines = {name: [] for name in cof_names}
        for line in lines:
            if not (line.startswith("ATOM") or line.startswith("HETATM")): continue
            rn = line[17:20].strip().upper()
            if remove_water and rn in water_res: continue
            if rn == c["ligand"]: l_lines.append(line)
            elif rn in cof_names: cf_lines[rn].append(line)
            elif line.startswith("ATOM"): p_lines.append(line)
        def wpdb(name, ls):
            path = os.path.join(c["outdir"], f"{name}.pdb")
            with open(path, "w") as f: f.writelines(ls); f.write("END\n")
            self.ok(f"  {name}.pdb ({len(ls)} lines)")
            return path
        if not p_lines: self.warn("No ATOM records for protein!")
        if not l_lines: raise RuntimeError(f"No HETATM for ligand '{c['ligand']}'.")
        pp = wpdb("protein", p_lines)
        lp = wpdb(c["ligand"], l_lines)
        cof_pdbs = []
        for cf in cofactors:
            nm = cf["name"]
            if cf_lines.get(nm): cof_pdbs.append((nm, wpdb(nm, cf_lines[nm])))
            else: self.warn(f"No HETATM for cofactor '{nm}' — skipping.")
        if remove_water: self.ok("Water molecules removed.")
        self.step("split", "done")
        return pp, lp, cof_pdbs

    def parameterize(self, pdb, resname, charge):
        self.hdr(f"STEP 2 — Parameterising {resname}")
        c = self.cfg
        mol2   = os.path.join(c["outdir"], f"{resname}.mol2")
        frcmod = os.path.join(c["outdir"], f"{resname}.frcmod")
        try:    charge_int = int(str(charge).strip())
        except: charge_int = 0
        auto_q, total_e = detect_pdb_charge(pdb)
        if (total_e + charge_int) % 2 != 0:
            self.warn(f"[{resname}] q={charge_int} → ODD electrons. Auto-correct to q={auto_q}.")
            charge_int = auto_q
        else:
            self.info(f"[{resname}] q={charge_int}, {total_e+charge_int} electrons (EVEN) ✓")
        self.run(f"antechamber -i {pdb} -fi pdb -o {mol2} -fo mol2 "
                 f"-c bcc -nc {charge_int} -rn {resname} -s 2 -at gaff2",
                 f"antechamber → {resname}.mol2")
        self.run(f"parmchk2 -i {mol2} -f mol2 -o {frcmod}",
                 f"parmchk2 → {resname}.frcmod")
        return mol2, frcmod

    def parameterize_charmm(self, resname):
        """Convert ParamChem CGenFF output into ligand topology files."""
        c = self.cfg
        mol2 = str(c.get("cgenff_mol2", "")).strip()
        stream = str(c.get("cgenff_str", "")).strip()
        if not mol2 or not stream:
            raise RuntimeError(
                "CHARMM36 ligand setup requires the MOL2 submitted to ParamChem "
                "and the CGenFF .str file returned by ParamChem."
            )
        helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charmm_ligand.py")
        if not os.path.isfile(helper):
            raise RuntimeError(f"CHARMM ligand helper not found: {helper}")
        self.hdr(f"STEP 2 - CGenFF conversion for {resname}")
        cmd = (
            f"{shlex.quote(sys.executable)} {shlex.quote(helper)} "
            f"--resname {shlex.quote(resname)} --mol2 {shlex.quote(mol2)} "
            f"--stream {shlex.quote(stream)} --outdir {shlex.quote(c['outdir'])}"
        )
        self.run(cmd, f"CGenFF -> {resname}.itp + {resname}.prm")
        mol_pdb = os.path.join(c["outdir"], f"{resname}_parmed.pdb")
        itp = os.path.join(c["outdir"], f"{resname}.itp")
        prm = os.path.join(c["outdir"], f"{resname}.prm")
        return mol_pdb, itp, prm

    def run_tleap(self, resname, mol2, frcmod):
        self.hdr(f"STEP 3 — tleap: AMBER topology for {resname}")
        self.step("tleap", "running")
        c = self.cfg
        prmtop = os.path.join(c["outdir"], f"{resname}.prmtop")
        rst7   = os.path.join(c["outdir"], f"{resname}.rst7")
        tin    = os.path.join(c["outdir"], f"tleap_{resname}.in")
        leaprc = FF_LEAPRC.get(c["forcefield"], "oldff/leaprc.ff99SB")
        with open(tin, "w") as f:
            f.write(f"source {leaprc}\nsource leaprc.gaff2\n"
                    f"MOL = loadmol2 {mol2}\nloadamberparams {frcmod}\n"
                    f"saveamberparm MOL {prmtop} {rst7}\nquit\n")
        self.run(f"tleap -f {tin}", f"tleap → {resname}.prmtop + {resname}.rst7")
        self.step("tleap", "done")
        return prmtop, rst7

    def convert_parmed(self, resname, prmtop, rst7):
        self.hdr(f"STEP 4 — parmed: {resname} → GROMACS")
        self.step("parmed", "running")
        c = self.cfg
        import parmed as pmd
        raw_top = os.path.join(c["outdir"], f"{resname}_raw.top")
        mol_pdb = os.path.join(c["outdir"], f"{resname}_parmed.pdb")
        struct  = pmd.load_file(prmtop, rst7)
        struct.save(raw_top, overwrite=True)
        struct.save(mol_pdb, overwrite=True)
        itp, prm = self._split_top(resname, raw_top)
        self.step("parmed", "done")
        return mol_pdb, itp, prm

    def _split_top(self, resname, raw_top):
        c = self.cfg
        with open(raw_top) as f: lines = f.readlines()
        prm_sec = {"atomtypes"}
        itp_sec = {"moleculetype","atoms","bonds","angles","dihedrals","pairs","exclusions","impropers"}
        pl, il, cur = [], [], None
        for line in lines:
            s = line.strip()
            if s.startswith("[") and "]" in s:
                cur = s.strip("[]").strip().lower()
                if cur in prm_sec: pl.append(line)
                elif cur in itp_sec: il.append(line)
                continue
            if cur in prm_sec: pl.append(line)
            elif cur in itp_sec: il.append(line)
        prm = os.path.join(c["outdir"], f"{resname}.prm")
        itp = os.path.join(c["outdir"], f"{resname}.itp")
        with open(prm, "w") as f: f.writelines(pl)
        with open(itp, "w") as f: f.writelines(il)
        self.ok(f"  → {resname}.prm  {resname}.itp")
        return itp, prm

    def make_gro(self, pdb, gro, lbl=""):
        self.run(f"gmx editconf -f {pdb} -o {gro}",
                 f"editconf → {os.path.basename(gro)} {lbl}")

    def process_protein(self, protein_pdb):
        self.hdr("STEP 6 — gmx pdb2gmx: Protein")
        self.step("pdb2gmx", "running")
        c = self.cfg
        ph_flags    = ph_to_pdb2gmx_flags(c["ph"])
        protein_gro = os.path.join(c["outdir"], "protein.gro")
        topol_top   = os.path.join(c["outdir"], "topol.top")
        posre_itp   = os.path.join(c["outdir"], "posre.itp")
        water_name  = WATER_PDB2GMX.get(c["water"], c["water"])
        forcefield = c["forcefield"]
        gmx_cmd = "gmx"
        if forcefield == CHARMM_FORCEFIELD:
            if not os.path.isfile(os.path.join(CHARMM_FF_DIR, "forcefield.itp")):
                raise RuntimeError(
                    f"Installed CHARMM36 force field was not found: {CHARMM_FF_DIR}"
                )
            ff_copy = os.path.join(c["outdir"], f"{CHARMM_FORCEFIELD}.ff")
            if not os.path.isdir(ff_copy):
                shutil.copytree(CHARMM_FF_DIR, ff_copy)
            gmx_cmd = f"GMXLIB={shlex.quote(c['outdir'])} gmx"
            self.info(f"  CHARMM36/CGenFF force field: {CHARMM_FORCEFIELD}")
        self.info(f"  pH {c['ph']} → pdb2gmx flags: {ph_flags or '(none)'}")
        # Pass 500 newlines so any per-residue interactive prompts auto-accept defaults
        self.run(f"{gmx_cmd} pdb2gmx -f {protein_pdb} -o {protein_gro} "
                 f"-p {topol_top} -i {posre_itp} "
                 f"-ff {shlex.quote(forcefield)} -water {water_name} -ignh {ph_flags}",
                 f"pdb2gmx → protein.gro [pH {c['ph']}]",
                 inp="\n" * 500)
        for fi in glob.glob("topol_*.itp"):
            dst = os.path.join(c["outdir"], fi)
            if not os.path.exists(dst): shutil.move(fi, dst)
        self.step("pdb2gmx", "done")
        return protein_gro, topol_top

    def assemble_topology(self, topol_top, lig_itp, lig_prm, cof_itps):
        self.hdr("STEP 7 — Assembling topol.top")
        self.step("topology", "running")
        c = self.cfg
        with open(topol_top) as f: content = f.read()
        pfx = c["outdir"].rstrip("/") + "/"
        content = content.replace(f'#include "{pfx}', '#include "')
        lines = content.splitlines(keepends=True)
        new, inserted, in_mol, mol_done = [], False, False, False
        for line in lines:
            s = line.strip()
            if not inserted and s.startswith("#include") and ".ff" in s:
                new.append(line); new.append("\n")
                for nm, itp, prm in cof_itps:
                    if prm: new.append(f'#include "{nm}.prm"\n')
                new.append(f'#include "{c["ligand"]}.prm"\n\n')
                for nm, itp, prm in cof_itps:
                    if itp:
                        new.append(f'#include "{nm}.itp"\n')
                        new.append(f'; Position restraints for {nm}\n')
                        new.append(f'#ifdef POSRES\n#include "posre_{nm}.itp"\n#endif\n\n')
                new.append(f'#include "{c["ligand"]}.itp"\n')
                new.append(f'; Position restraints for {c["ligand"]}\n')
                new.append(f'#ifdef POSRES\n#include "posre_{c["ligand"]}.itp"\n#endif\n\n')
                inserted = True; continue
            if s.startswith("[ molecules ]") or s.startswith("[molecules]"):
                in_mol = True; new.append(line); continue
            if in_mol and not mol_done:
                if s.startswith("[") and "molecules" not in s.lower():
                    for nm, itp, prm in cof_itps:
                        if itp: new.append(f'{nm:<20} 1\n')
                    new.append(f'{c["ligand"]:<20} 1\n')
                    mol_done = True; in_mol = False
            new.append(line)
        if in_mol and not mol_done:
            for nm, itp, prm in cof_itps:
                if itp: new.append(f'{nm:<20} 1\n')
            new.append(f'{c["ligand"]:<20} 1\n')
        with open(topol_top, "w") as f: f.writelines(new)
        self.ok("  topol.top patched")
        for src in [lig_itp, lig_prm] + [x for _, i, p in cof_itps for x in [i, p]]:
            if src and os.path.exists(src):
                dst = os.path.join(c["outdir"], os.path.basename(src))
                if os.path.abspath(src) != os.path.abspath(dst): shutil.copy(src, dst)
        self.step("topology", "done")

    def build_complex_gro(self, protein_gro, lig_gro, cof_gros):
        self.hdr("STEP 8 — Building complex.gro")
        self.step("complex", "running")
        c = self.cfg
        def read_gro(p):
            with open(p) as f: ls = f.readlines()
            n = int(ls[1].strip()); return n, ls[2:2+n], ls[-1]
        n_p, a_p, box = read_gro(protein_gro)
        n_l, a_l, _   = read_gro(lig_gro)
        total = n_p + n_l; atoms = a_p + a_l
        for nm, cgro in cof_gros:
            if cgro and os.path.exists(cgro):
                n_c, a_c, _ = read_gro(cgro); atoms += a_c; total += n_c
        out = os.path.join(c["outdir"], "complex.gro")
        with open(out, "w") as f:
            f.write(f"Complex: Protein + {c['ligand']}\n {total}\n")
            f.writelines(atoms); f.write(box)
        self.ok(f"  complex.gro ({total} atoms)")
        self.step("complex", "done")
        return out

    def make_pipeline_ndx(self, gro_or_tpr):
        """Build index.ndx in outdir containing standard + ligand/cofactor groups.

        Uses gmx make_ndx on *gro_or_tpr* (the ionized .gro or any .tpr).
        Adds one residue-name group per ligand/cofactor so that tc-grps in the
        MDP files and trjconv stdin selections all resolve correctly.
        Returns the path to index.ndx, or None on failure.
        """
        self.hdr("INDEX — gmx make_ndx: building index.ndx")
        c   = self.cfg
        ndx = os.path.join(c["outdir"], "index.ndx")
        lig = c["ligand"]
        cof_names = [cf["name"] for cf in c.get("cofactors", [])]

        # Build an interactive make_ndx session:
        #   "r LIG"  → create a group containing all atoms of residue LIG
        #   "name N LIG"  → rename the last group to its residue name
        #   repeat for each cofactor, then "q" to quit
        cmds = []
        for name in [lig] + cof_names:
            cmds.append(f"r {name}")          # select by residue name
            cmds.append(f"name {'{}'} {name}")  # placeholder; replaced below

        # We don't know the group numbers ahead of time, so we use a two-pass
        # approach: first call make_ndx with just "q" to list existing groups,
        # count them, then call again with the real rename commands.
        try:
            r0 = subprocess.run(
                f"gmx make_ndx -f {shlex.quote(gro_or_tpr)} -o {shlex.quote(ndx)}",
                shell=True, input="q\n", capture_output=True, text=True, timeout=60)
            out0 = r0.stderr + r0.stdout
            # Count how many groups exist before we add ours
            existing = len(re.findall(r'^\s*\d+\s+\w', out0, re.MULTILINE))
        except Exception as e:
            self.warn(f"make_ndx (pass 1) failed: {e}"); return None

        # Build the real stdin: for each molecule add "r NAME\n" then rename
        stdin_lines = []
        next_idx = existing          # new groups get indices starting here
        for name in [lig] + cof_names:
            stdin_lines.append(f"r {name}")
            stdin_lines.append(f"name {next_idx} {name}")
            next_idx += 1
        stdin_lines.append("q")
        stdin_str = "\n".join(stdin_lines) + "\n"

        try:
            r1 = subprocess.run(
                f"gmx make_ndx -f {shlex.quote(gro_or_tpr)} -o {shlex.quote(ndx)}",
                shell=True, input=stdin_str, capture_output=True, text=True, timeout=60)
            out1 = r1.stderr + r1.stdout
            for line in out1.splitlines():
                self.info(f"      {line}")
            if r1.returncode != 0:
                self.warn(f"make_ndx exited {r1.returncode} — index.ndx may be incomplete")
        except Exception as e:
            self.warn(f"make_ndx (pass 2) failed: {e}"); return None

        if os.path.exists(ndx):
            self.ok(f"  index.ndx written ({os.path.getsize(ndx)} bytes)")
            return ndx
        self.warn("index.ndx not created"); return None

    def cleanup(self):
        pats = ["ANTECHAMBER_*.AC","ANTECHAMBER_*.AC0","ANTECHAMBER_BOND_TYPE.AC",
                "ANTECHAMBER_BOND_TYPE.AC0","ATOMTYPE.INF","sqm.in","sqm.out",
                "sqm.pdb","leap.log","NEWPDB.PDB","PREP.INF"]
        removed = [f for p in pats for f in glob.glob(p) if not os.remove(f)]
        self.ok(f"Cleaned {len(removed)} temp files")

    def write_mdp_files(self):
        self.hdr("STEP 9 — Writing MDP files")
        self.step("mdp", "running")
        c = self.cfg
        grps = ["Protein", c["ligand"]]
        for cf in c.get("cofactors", []):
            if cf["name"] not in grps: grps.append(cf["name"])
        grps.append("Water_and_ions")
        tc  = " ".join(grps)
        tau = " ".join(["0.1"] * len(grps))
        ref = " ".join([str(c["temperature"])] * len(grps))
        if c["forcefield"] == CHARMM_FORCEFIELD:
            short_nb = ("cutoff-scheme=Verlet\ncoulombtype=PME\nrcoulomb=1.2\n"
                        "vdwtype=Cut-off\nvdw-modifier=Force-switch\n"
                        "rvdw-switch=1.0\nrvdw=1.2\nDispCorr=no\n")
            dyn_nb = ("cutoff-scheme=Verlet\nnstlist=10\nrlist=1.2\nrcoulomb=1.2\n"
                      "vdwtype=Cut-off\nvdw-modifier=Force-switch\n"
                      "rvdw-switch=1.0\nrvdw=1.2\ncoulombtype=PME\n"
                      "pme_order=4\nfourierspacing=0.16\n")
            dispcorr = "DispCorr=no"
        else:
            short_nb = "cutoff-scheme=Verlet\ncoulombtype=PME\nrcoulomb=1.0\nrvdw=1.0\n"
            dyn_nb = ("cutoff-scheme=Verlet\nnstlist=10\nrcoulomb=1.0\nrvdw=1.0\n"
                      "coulombtype=PME\npme_order=4\nfourierspacing=0.16\n")
            dispcorr = "DispCorr=EnerPres"
        ions = f";ions.mdp\nintegrator=steep\nnsteps=0\nnstlist=1\n{short_nb}pbc=xyz\n"
        em   = f";em.mdp\nintegrator=steep\nemtol=1000.0\nemstep=0.01\nnsteps={c['em_steps']}\nnstlist=1\n{short_nb}pbc=xyz\n"
        nvt  = f";nvt.mdp\ndefine=-DPOSRES\nintegrator=md\ndt=0.002\nnsteps={c['nvt_steps']}\nnstxout=500\nnstvout=500\nnstenergy=500\nnstlog=500\ncontinuation=no\nconstraint_algorithm=lincs\nconstraints=h-bonds\nlincs_iter=1\nlincs_order=4\n{dyn_nb}tcoupl=V-rescale\ntc-grps={tc}\ntau_t={tau}\nref_t={ref}\npcoupl=no\npbc=xyz\n{dispcorr}\ngen_vel=yes\ngen_temp={c['temperature']}\ngen_seed=-1\n"
        npt  = f";npt.mdp\ndefine=-DPOSRES\nintegrator=md\ndt=0.002\nnsteps={c['npt_steps']}\nnstxout=500\nnstvout=500\nnstenergy=500\nnstlog=500\ncontinuation=yes\nconstraint_algorithm=lincs\nconstraints=h-bonds\nlincs_iter=1\nlincs_order=4\n{dyn_nb}tcoupl=V-rescale\ntc-grps={tc}\ntau_t={tau}\nref_t={ref}\npcoupl=Parrinello-Rahman\npcoupltype=isotropic\ntau_p=2.0\nref_p={c['pressure']}\ncompressibility=4.5e-5\nrefcoord_scaling=com\npbc=xyz\n{dispcorr}\ngen_vel=no\n"
        md   = f";md.mdp\nintegrator=md\ndt=0.002\nnsteps={c['md_steps']}\nnstxout-compressed=5000\nnstenergy=5000\nnstlog=5000\ncontinuation=yes\nconstraint_algorithm=lincs\nconstraints=h-bonds\nlincs_iter=1\nlincs_order=4\n{dyn_nb}tcoupl=V-rescale\ntc-grps={tc}\ntau_t={tau}\nref_t={ref}\npcoupl=Parrinello-Rahman\npcoupltype=isotropic\ntau_p=2.0\nref_p={c['pressure']}\ncompressibility=4.5e-5\npbc=xyz\n{dispcorr}\ngen_vel=no\n"
        mdp = {}
        for fname, content in [("ions.mdp",ions),("em.mdp",em),("nvt.mdp",nvt),("npt.mdp",npt),("md.mdp",md)]:
            p = os.path.join(c["outdir"], fname)
            with open(p, "w") as f: f.write(content)
            mdp[fname] = p
            self.ok(f"  Written: {p}")
        self.step("mdp", "done")
        return mdp

    def prepare_system(self, complex_gro, topol_top, mdp):
        c = self.cfg
        self.hdr("STEP 10 — Box + Solvate + Ions")
        self.step("solvate", "running")
        boxed    = os.path.join(c["outdir"], "boxed.gro")
        solvated = os.path.join(c["outdir"], "solvated.gro")
        ions_tpr = os.path.join(c["outdir"], "ions.tpr")
        ionized  = os.path.join(c["outdir"], "ionized.gro")
        ndx      = os.path.join(c["outdir"], "index.ndx")
        self.run(f"gmx editconf -f {complex_gro} -o {boxed} -c -d {c['boxdist']} -bt {c['boxtype']}",
                 "editconf \u2192 boxed.gro", _step_id="editconf")
        wb = WATER_BOX.get(c["water"])
        if wb is None:
            if os.path.exists(OPC_CUSTOM_BOX): wb = OPC_CUSTOM_BOX
            else: wb = "spc216.gro"; self.warn("OPC box not found \u2192 spc216.gro fallback.")
        self.run(f"gmx solvate -cp {boxed} -cs {wb} -o {solvated} -p {topol_top}", "solvate \u2192 solvated.gro", _step_id="solvate")
        self.run(f"gmx grompp -f {mdp['ions.mdp']} -c {solvated} -p {topol_top} -o {ions_tpr}", "grompp \u2192 ions.tpr", _step_id="grompp_ions", confirm_issues=True, maxwarn_on_approval=2)
        # genion: use index.ndx if already built; SOL group is always in default index
        ndx_flag = f"-n {ndx}" if os.path.exists(ndx) else ""
        self.run(f"echo 'SOL' | gmx genion -s {ions_tpr} -o {ionized} -p {topol_top} {ndx_flag} -pname NA -nname CL -neutral",
                 "genion \u2192 ionized.gro", _step_id="genion")
        # Build index.ndx now that ionized.gro has all molecules (protein + ligand + cofactors + SOL + ions)
        self.make_pipeline_ndx(ionized)
        self.step("solvate", "done")
        return ionized

    def energy_minimisation(self, ionized, topol_top, mdp):
        self.hdr("STEP 11 — Energy Minimisation")
        self.step("em", "running")
        c = self.cfg
        em_tpr  = os.path.join(c["outdir"], "em.tpr")
        em_base = os.path.join(c["outdir"], "em")
        self.run(f"gmx grompp -f {mdp['em.mdp']} -c {ionized} -p {topol_top} -o {em_tpr}", "grompp → em.tpr", _step_id="grompp_em", confirm_issues=True, maxwarn_on_approval=5)
        em_issues = self._mdrun(f"gmx mdrun -v -deffnm {em_base}", "Energy Minimisation", em_base+".log", c.get("em_steps",5000), "em", _step_id="mdrun_em")
        
        filtered = []
        for issue in em_issues:
            if not should_ignore_issue(issue["msg"], c.get("ignored_errors", [])):
                filtered.append(issue)
        if filtered:
            self.warn("Energy Minimisation warnings/errors detected.")
            if not job_wait_for_decision(self.jid, "Energy Minimisation", filtered):
                raise RuntimeError("Stopped by user after Energy Minimisation warnings.")
                
        em_gro = em_base + ".gro"
        if not os.path.exists(em_gro): raise RuntimeError("em.gro missing — EM failed.")
        self.step("em", "done")
        return em_gro

    def nvt_equilibration(self, em_gro, topol_top, mdp):
        self.hdr(f"STEP 12 — NVT ({steps_to_time(self.cfg['nvt_steps'])})")
        self.step("nvt", "running")
        c = self.cfg
        nvt_tpr  = os.path.join(c["outdir"], "nvt.tpr")
        nvt_base = os.path.join(c["outdir"], "nvt")
        ndx = os.path.join(c["outdir"], "index.ndx")
        ndx_flag = f"-n {ndx}" if os.path.exists(ndx) else ""
        self.run(f"gmx grompp -f {mdp['nvt.mdp']} -c {em_gro} -r {em_gro} -p {topol_top} {ndx_flag} -o {nvt_tpr}", "grompp → nvt.tpr", _step_id="grompp_nvt", confirm_issues=True, maxwarn_on_approval=5)
        self._mdrun(f"gmx mdrun -deffnm {nvt_base}", "NVT Equilibration", nvt_base+".log", c["nvt_steps"], _step_id="mdrun_nvt")
        nvt_gro = nvt_base + ".gro"
        if not os.path.exists(nvt_gro): raise RuntimeError("nvt.gro missing.")
        self.step("nvt", "done")
        return nvt_gro

    def npt_equilibration(self, nvt_gro, topol_top, mdp):
        self.hdr(f"STEP 13 — NPT ({steps_to_time(self.cfg['npt_steps'])})")
        self.step("npt", "running")
        c = self.cfg
        npt_tpr  = os.path.join(c["outdir"], "npt.tpr")
        npt_base = os.path.join(c["outdir"], "npt")
        ndx = os.path.join(c["outdir"], "index.ndx")
        ndx_flag = f"-n {ndx}" if os.path.exists(ndx) else ""
        self.run(f"gmx grompp -f {mdp['npt.mdp']} -c {nvt_gro} -r {nvt_gro} -p {topol_top} {ndx_flag} -o {npt_tpr}", "grompp → npt.tpr", _step_id="grompp_npt", confirm_issues=True, maxwarn_on_approval=5)
        self._mdrun(f"gmx mdrun -deffnm {npt_base}", "NPT Equilibration", npt_base+".log", c["npt_steps"], _step_id="mdrun_npt")
        npt_gro = npt_base + ".gro"
        if not os.path.exists(npt_gro): raise RuntimeError("npt.gro missing.")
        self.step("npt", "done")
        return npt_gro

    def production_md(self, npt_gro, topol_top, mdp):
        self.hdr(f"STEP 14 — Production MD ({steps_to_time(self.cfg['md_steps'])})")
        self.step("md", "running")
        c = self.cfg
        md_tpr  = os.path.join(c["outdir"], "md.tpr")
        md_base = os.path.join(c["outdir"], "md")
        ndx = os.path.join(c["outdir"], "index.ndx")
        ndx_flag = f"-n {ndx}" if os.path.exists(ndx) else ""
        self.run(f"gmx grompp -f {mdp['md.mdp']} -c {npt_gro} -p {topol_top} {ndx_flag} -o {md_tpr}", "grompp → md.tpr", _step_id="grompp_md", confirm_issues=True, maxwarn_on_approval=5)
        self._mdrun(f"gmx mdrun -deffnm {md_base}", "Production MD", md_base+".log", c["md_steps"], _step_id="mdrun_md")
        self.ok("Production MD complete!")
        self.step("md", "done")

    def pbc_correction(self, outdir, do_pbc=True):
        self.hdr("STEP 15 — PBC Correction")
        self.step("pbc", "running")
        md_tpr = os.path.join(outdir, "md.tpr")
        md_xtc = os.path.join(outdir, "md.xtc")
        if not do_pbc:
            self.info("PBC correction skipped — using raw md.xtc")
            self.step("pbc", "done")
            return md_xtc
        nopbc  = os.path.join(outdir, "md_noPBC.xtc")
        fit    = os.path.join(outdir, "md_noPBC_fit.xtc")
        ndx    = os.path.join(outdir, "index.ndx")
        ndx_flag = f"-n {ndx}" if os.path.exists(ndx) else ""
        self.run(f"printf 'Protein\nSystem\n' | gmx trjconv -s {md_tpr} -f {md_xtc} -o {nopbc} {ndx_flag} -pbc mol -center",
                 "Pass 1: trjconv -pbc mol -center", _step_id="pbc1")
        self.run(f"printf 'Backbone\nSystem\n' | gmx trjconv -s {md_tpr} -f {nopbc} -o {fit} {ndx_flag} -fit rot+trans",
                 "Pass 2: trjconv -fit rot+trans", _step_id="pbc2")
        self.ok(f"Clean trajectory: {fit}")
        self.step("pbc", "done")
        return fit

    def run_one(self, outdir):
        c = self.cfg
        orig = c["outdir"]; c["outdir"] = outdir
        os.makedirs(outdir, exist_ok=True)
        src_pdb = c["input"]
        dst_pdb = os.path.join(outdir, os.path.basename(src_pdb))
        if os.path.abspath(src_pdb) != os.path.abspath(dst_pdb):
            try: shutil.copy2(src_pdb, dst_pdb)
            except Exception: pass
        T = 15
        try:
            self.prog(1, T, "Splitting PDB")
            pp, lp, cof_pdbs = self.split_complex()
            self.prog(2, T, f"Parameterising {c['ligand']}")
            self.step("param_lig", "running")
            if c["forcefield"] == CHARMM_FORCEFIELD:
                if c.get("cofactors"):
                    raise RuntimeError("CHARMM36 mode currently supports the selected ligand only; remove cofactors.")
                lmpdb, litp, lprm = self.parameterize_charmm(c["ligand"])
            else:
                lm, lf = self.parameterize(lp, c["ligand"], c["nc_lig"])
                lpt, lr = self.run_tleap(c["ligand"], lm, lf)
                lmpdb, litp, lprm = self.convert_parmed(c["ligand"], lpt, lr)
            self.step("param_lig", "done")
            cof_itps = []; cof_gros = []
            for cf_info, (cf_nm, cf_pdb) in zip(c.get("cofactors", []), cof_pdbs):
                self.prog(3, T, f"Parameterising {cf_nm}")
                cm, cfm = self.parameterize(cf_pdb, cf_nm, cf_info.get("charge", "0"))
                cpt, cr = self.run_tleap(cf_nm, cm, cfm)
                cmpdb, citp, cprm = self.convert_parmed(cf_nm, cpt, cr)
                cof_itps.append((cf_nm, citp, cprm))
            self.prog(4, T, "Creating .gro files")
            self.step("gro_files", "running")
            lgro = os.path.join(outdir, f"{c['ligand']}.gro")
            self.make_gro(lmpdb, lgro, f"[{c['ligand']}]")
            
            # Generate ligand position restraints
            posre_lig_itp = os.path.join(outdir, f"posre_{c['ligand']}.itp")
            self.run(f"echo 'System' | gmx genrestr -f {shlex.quote(lgro)} -o {shlex.quote(posre_lig_itp)} -fc 1000 1000 1000",
                     f"genrestr → posre_{c['ligand']}.itp", _step_id="genrestr_ligand")
            
            for (cf_nm, citp, cprm), (_, cf_pdb) in zip(cof_itps, cof_pdbs):
                cmpdb_p = os.path.join(outdir, f"{cf_nm}_parmed.pdb")
                cgro_p  = os.path.join(outdir, f"{cf_nm}.gro")
                if os.path.exists(cmpdb_p):
                    self.make_gro(cmpdb_p, cgro_p, f"[{cf_nm}]")
                    cof_gros.append((cf_nm, cgro_p))
                    # Generate cofactor position restraints
                    posre_cf_itp = os.path.join(outdir, f"posre_{cf_nm}.itp")
                    self.run(f"echo 'System' | gmx genrestr -f {shlex.quote(cgro_p)} -o {shlex.quote(posre_cf_itp)} -fc 1000 1000 1000",
                             f"genrestr → posre_{cf_nm}.itp", _step_id=f"genrestr_{cf_nm}")
                else: cof_gros.append((cf_nm, None))
            self.step("gro_files", "done")
            self.prog(5, T, "pdb2gmx")
            pgro, topol = self.process_protein(pp)
            self.prog(6, T, "Assembling topology")
            self.assemble_topology(topol, litp, lprm, cof_itps)
            self.prog(7, T, "Building complex.gro")
            cgro = self.build_complex_gro(pgro, lgro, cof_gros)
            self.cleanup()
            if c.get("skip_md"):
                self.prog(T, T, "Done (topology only)")
                c["outdir"] = orig
                return {"fit_xtc": None, "outdir": outdir}
            self.prog(8, T, "Writing MDP files")
            mdp = self.write_mdp_files()
            self.prog(9, T, "Box + Solvate + Ions")
            ionized = self.prepare_system(cgro, topol, mdp)
            self.prog(10, T, "Energy Minimisation")
            em_gro = self.energy_minimisation(ionized, topol, mdp)
            self.prog(11, T, f"NVT ({steps_to_time(c['nvt_steps'])})")
            nvt_gro = self.nvt_equilibration(em_gro, topol, mdp)
            self.prog(12, T, f"NPT ({steps_to_time(c['npt_steps'])})")
            npt_gro = self.npt_equilibration(nvt_gro, topol, mdp)
            if not c.get("skip_production"):
                self.prog(13, T, f"Production MD ({steps_to_time(c['md_steps'])})")
                self.production_md(npt_gro, topol, mdp)
                self.prog(14, T, "PBC Correction")
                fit = self.pbc_correction(outdir, do_pbc=c.get("do_pbc", True))
            else: fit = None
            self.prog(T, T, "Run complete!")
            c["outdir"] = orig
            return {"fit_xtc": fit, "outdir": outdir,
                    "md_tpr": os.path.join(outdir, "md.tpr"),
                    "md_edr": os.path.join(outdir, "md.edr")}
        except Exception:
            c["outdir"] = orig; raise

    def run_all(self):
        c = self.cfg
        base = c["outdir"]
        n_runs = max(1, int(c.get("n_runs", 1)))
        results = []
        try:
            if _AUTO_HAS_CUDA:
                job_log(self.jid, "ok",
                        f"GPU acceleration: CUDA {_AUTO_CUDA_VER} detected "
                        f"— mdrun will use -ntmpi 1 -gpu_id {c.get('gpu_id','0')}")
            else:
                job_log(self.jid, "info",
                        "GPU acceleration: No CUDA GPU detected — mdrun runs on CPU")
            for i in range(1, n_runs + 1):
                if job_is_cancelled(self.jid): break
                with jobs_lock:
                    if self.jid in jobs:
                        jobs[self.jid]["step_states"] = {s: "pending" for s, _ in PIPELINE_STEPS}
                outdir = os.path.join(base, f"run_{i}") if n_runs > 1 else base
                if n_runs > 1: self.hdr(f"══ RUN {i} / {n_runs} ══")
                result = self.run_one(outdir)
                results.append(result)
                self.ok(f"Run {i} complete → {outdir}")
            job_done(self.jid, result={"runs": results, "n_runs": n_runs, "base": base})
        except RuntimeError as e:
            job_done(self.jid, error=str(e))
        except Exception as e:
            job_done(self.jid, error=f"Unexpected error: {e}")

# ──────────────────────────────────────────
#  PREP WORKER  (all steps through full Energy Minimisation)
# ──────────────────────────────────────────
class PrepWorker(Pipeline):
    """Runs every topology step and a full Energy Minimisation (CPU or GPU).
    Output folder contains em.gro + all topology/MDP files ready for
    NVT → NPT → Production MD on any system."""

    def run_all(self):
        c = self.cfg
        base = c["outdir"]
        try:
            use_gpu = c.get("use_gpu", False)
            if _AUTO_HAS_CUDA and use_gpu:
                job_log(self.jid, "ok",
                        f"GPU acceleration: CUDA {_AUTO_CUDA_VER} detected "
                        f"— mdrun will use -ntmpi 1 -gpu_id {c.get('gpu_id', '0')}")
            elif _AUTO_HAS_CUDA:
                job_log(self.jid, "info",
                        f"GPU detected (CUDA {_AUTO_CUDA_VER}) but CPU mode selected.")
            else:
                job_log(self.jid, "info",
                        "No CUDA GPU detected — running on CPU")
            job_log(self.jid, "header",
                    f"{'─'*52}\n  PREP MODE — topology + full EM\n  Target: {base}\n{'─'*52}")
            with jobs_lock:
                if self.jid in jobs:
                    jobs[self.jid]["step_states"] = {s: "pending" for s, _ in PIPELINE_STEPS}
            result = self.run_one_prep(base)
            job_done(self.jid, result={"prep": result, "base": base})
        except RuntimeError as e:
            job_done(self.jid, error=str(e))
        except Exception as e:
            job_done(self.jid, error=f"Unexpected error: {e}")

    def run_one_prep(self, outdir):
        """All pipeline steps up to and including full Energy Minimisation."""
        c = self.cfg
        orig = c.get("outdir", outdir)
        c["outdir"] = outdir
        os.makedirs(outdir, exist_ok=True)
        src_pdb = c["input"]
        dst_pdb = os.path.join(outdir, os.path.basename(src_pdb))
        if os.path.abspath(src_pdb) != os.path.abspath(dst_pdb):
            try: shutil.copy2(src_pdb, dst_pdb)
            except Exception: pass
        T = 10
        try:
            # ── Step 1: Split PDB ──────────────────────────────────
            self.prog(1, T, "Splitting PDB")
            pp, lp, cof_pdbs = self.split_complex()

            # ── Step 2: Parameterise ligand ────────────────────────
            self.prog(2, T, f"Parameterising {c['ligand']}")
            self.step("param_lig", "running")
            if c["forcefield"] == CHARMM_FORCEFIELD:
                if c.get("cofactors"):
                    raise RuntimeError("CHARMM36 mode currently supports the selected ligand only; remove cofactors.")
                lmpdb, litp, lprm = self.parameterize_charmm(c["ligand"])
            else:
                lm, lf = self.parameterize(lp, c["ligand"], c["nc_lig"])
                lpt, lr = self.run_tleap(c["ligand"], lm, lf)
                lmpdb, litp, lprm = self.convert_parmed(c["ligand"], lpt, lr)
            self.step("param_lig", "done")

            # ── Step 3: Parameterise cofactors ─────────────────────
            cof_itps = []; cof_gros = []
            for cf_info, (cf_nm, cf_pdb) in zip(c.get("cofactors", []), cof_pdbs):
                self.prog(3, T, f"Parameterising {cf_nm}")
                cm, cfm = self.parameterize(cf_pdb, cf_nm, cf_info.get("charge", "0"))
                cpt, cr = self.run_tleap(cf_nm, cm, cfm)
                cmpdb, citp, cprm = self.convert_parmed(cf_nm, cpt, cr)
                cof_itps.append((cf_nm, citp, cprm))

            # ── Step 4: Create .gro files (ParmEd → GROMACS) ───────
            self.prog(4, T, "Creating .gro files")
            self.step("gro_files", "running")
            lgro = os.path.join(outdir, f"{c['ligand']}.gro")
            self.make_gro(lmpdb, lgro, f"[{c['ligand']}]")
            
            # Generate ligand position restraints
            posre_lig_itp = os.path.join(outdir, f"posre_{c['ligand']}.itp")
            self.run(f"echo 'System' | gmx genrestr -f {shlex.quote(lgro)} -o {shlex.quote(posre_lig_itp)} -fc 1000 1000 1000",
                     f"genrestr → posre_{c['ligand']}.itp", _step_id="genrestr_ligand")
            
            for (cf_nm, citp, cprm), (_, cf_pdb) in zip(cof_itps, cof_pdbs):
                cmpdb_p = os.path.join(outdir, f"{cf_nm}_parmed.pdb")
                cgro_p  = os.path.join(outdir, f"{cf_nm}.gro")
                if os.path.exists(cmpdb_p):
                    self.make_gro(cmpdb_p, cgro_p, f"[{cf_nm}]")
                    cof_gros.append((cf_nm, cgro_p))
                    # Generate cofactor position restraints
                    posre_cf_itp = os.path.join(outdir, f"posre_{cf_nm}.itp")
                    self.run(f"echo 'System' | gmx genrestr -f {shlex.quote(cgro_p)} -o {shlex.quote(posre_cf_itp)} -fc 1000 1000 1000",
                             f"genrestr → posre_{cf_nm}.itp", _step_id=f"genrestr_{cf_nm}")
                else:
                    cof_gros.append((cf_nm, None))
            self.step("gro_files", "done")

            # ── Step 5: pdb2gmx ────────────────────────────────────
            self.prog(5, T, "pdb2gmx")
            pgro, topol = self.process_protein(pp)

            # ── Step 6: Assemble topology ──────────────────────────
            self.prog(6, T, "Assembling topology")
            self.assemble_topology(topol, litp, lprm, cof_itps)

            # ── Step 7: Build complex.gro ──────────────────────────
            self.prog(7, T, "Building complex.gro")
            cgro = self.build_complex_gro(pgro, lgro, cof_gros)
            self.cleanup()

            # ── Step 8: Write MDP files ────────────────────────────
            self.prog(8, T, "Writing MDP files")
            mdp = self.write_mdp_files()

            # ── Step 9: Box + Solvate + Ions ──────────────────────
            self.prog(9, T, "Box + Solvate + Ions")
            ionized = self.prepare_system(cgro, topol, mdp)

            # ── Step 10: Full Energy Minimisation ─────────────────
            self.prog(10, T, f"Energy Minimisation ({c.get('em_steps', 100000)} steps)")
            em_gro = self.energy_minimisation(ionized, topol, mdp)

            self.prog(T, T, "Prep complete!")
            self.ok(f"\n✓ Prep complete → {outdir}")
            self.ok(f"  Files ready for NVT: em.gro  topol.top  *.itp  nvt.mdp  npt.mdp  md.mdp")
            self.ok(f"  On remote: gmx grompp -f nvt.mdp -c em.gro -r em.gro -p topol.top -o nvt.tpr")
            c["outdir"] = orig
            return {"outdir": outdir, "em_gro": em_gro, "topol": topol,
                    "mdp_nvt": mdp["nvt.mdp"], "mdp_npt": mdp["npt.mdp"],
                    "mdp_md": mdp["md.mdp"]}
        except Exception:
            c["outdir"] = orig; raise

# ──────────────────────────────────────────
#  MULTI-SIM BATCH RUNNER
# ──────────────────────────────────────────
def run_multi_worker(jid, payload):
    """Run full pipeline for each sim folder in payload['sims']."""
    sims       = payload.get("sims", [])          # [{name, pdb, outdir}]
    shared_cfg = payload.get("cfg", {})           # common settings
    prep_only  = payload.get("prep_only", False)  # stop after EM?

    total = len(sims)
    all_results = []
    for idx, sim in enumerate(sims):
        if job_is_cancelled(jid): break
        name   = sim.get("name", f"sim_{idx+1}")
        pdb    = sim.get("pdb", "")
        outdir = sim.get("outdir", os.path.join(shared_cfg.get("outdir","out"), name))

        if not os.path.exists(pdb):
            job_log(jid, "error", f"[{name}] PDB not found: {pdb}"); continue

        job_log(jid, "header",
                f"{'═'*52}\n  {idx+1}/{total}  {name}\n  {pdb}\n{'═'*52}")

        # Build per-sim cfg
        cfg = dict(shared_cfg)
        cfg["input"]  = pdb
        cfg["outdir"] = outdir
        # Normalise key names from JS payload
        if "ff" in cfg and "forcefield" not in cfg:
            cfg["forcefield"] = cfg.pop("ff")
        cfg.setdefault("forcefield", "amber19sb")
        cfg.setdefault("ph", 7.4)
        cfg.setdefault("nc_lig", "0")
        cfg.setdefault("cofactors", [])
        cfg.setdefault("boxtype", "dodecahedron")
        cfg.setdefault("boxdist", 1.0)
        cfg.setdefault("pressure", 1.0)
        cfg.setdefault("temperature", 300)
        cfg.setdefault("em_steps", 100000)
        cfg.setdefault("nvt_steps", 100000)
        cfg.setdefault("npt_steps", 100000)
        cfg.setdefault("md_steps", 2500000)
        # Per-sim ligand override from UI, else auto-detect from PDB
        sim_lig = sim.get("ligand", "").strip().upper()
        if sim_lig:
            cfg["ligand"] = sim_lig
            job_log(jid, "info", f"[{name}] Ligand (from UI): {cfg['ligand']}")
        elif not cfg.get("ligand"):
            ligs, cofs = _classify_hetatm_residues(pdb)
            # Prefer unknown residues; fall back to cofactors if none found
            all_hetatm = ligs if ligs else cofs
            cfg["ligand"] = all_hetatm[0] if all_hetatm else ""
            if cfg["ligand"]:
                src = "auto-detected" if ligs else "auto-detected (cofactor)"
                job_log(jid, "info", f"[{name}] Ligand ({src}): {cfg['ligand']}")
            else:
                job_log(jid, "warn",
                    f"[{name}] No HETATM residues found — skipping. "
                    f"Check PDB or enter ligand name manually in the UI.")
                continue
        os.makedirs(outdir, exist_ok=True)

        # Use a sub-job log that mirrors to parent job
        sub_jid = new_job()
        with jobs_lock:
            if sub_jid in jobs:
                jobs[sub_jid]["_mirror"] = jid   # forward logs to parent

        if prep_only:
            worker = PrepWorker(cfg, sub_jid)
            worker.run_all()
        else:
            worker = Pipeline(cfg, sub_jid)
            worker.run_all()

        # Collect result
        snap_r = snap(sub_jid)
        if snap_r and snap_r.get("status") == "error":
            err_msg = next((e["msg"] for e in reversed(snap_r.get("log",[])) if e["tag"]=="error"), "unknown error")
            job_log(jid, "error", f"[{name}] FAILED: {err_msg}")
        else:
            job_log(jid, "ok", f"[{name}] ✓ Complete → {outdir}")
            all_results.append({"name": name, "outdir": outdir})

    job_done(jid, result={"multi": True, "results": all_results,
                           "total": total, "prep_only": prep_only})

# ──────────────────────────────────────────
#  RUN HERE WORKER  (EM → NVT → NPT → MD → PBC from prepped folder)
# ──────────────────────────────────────────
class RunHereWorker(Pipeline):
    """Reads an already-prepped folder (ionized.gro + topol.top + *.mdp)
    and runs full EM → NVT → NPT → Production MD → PBC correction.
    CPU/GPU controlled by cfg['use_gpu'] and cfg['gpu_id']."""

    @staticmethod
    def _write_fresh_mdp(path, content_str):
        """Write MDP content to file, handling \n escapes in old-format strings."""
        # Normalise: if content has literal \n strings replace them
        if '\\n' in content_str:
            content_str = content_str.replace('\\n', '\n')
        with open(path, 'w') as f:
            f.write(content_str)

    def _build_mdp_dict(self, src, out, c):
        """Copy .itp/.prm/.mdp files from src→out, then write fresh MDPs with correct steps."""
        import shutil as _sh
        # Copy support files
        for fname in os.listdir(src):
            if fname.endswith(('.itp', '.prm')):
                sp = os.path.join(src, fname)
                op = os.path.join(out, fname)
                if not os.path.exists(op): _sh.copy2(sp, op)

        mdp = {}
        em_steps  = c.get("em_steps",  50000)
        nvt_steps = c.get("nvt_steps", 100000)
        npt_steps = c.get("npt_steps", 100000)
        md_steps  = c.get("md_steps",  2500000)
        T         = c.get("temperature", 300)
        pressure  = c.get("pressure", 1.0)

        # Detect tc-grps from existing nvt.mdp if present (preserves ligand names)
        tc_grps = "Protein Water_and_ions"
        tau_t   = "0.1 0.1"
        ref_t   = f"{T} {T}"
        for mf in ("nvt.mdp", "npt.mdp"):
            sp = os.path.join(src, mf)
            op = os.path.join(out, mf)
            src_p = sp if os.path.exists(sp) else (op if os.path.exists(op) else None)
            if src_p:
                try:
                    with open(src_p) as f: raw = f.read()
                    # Handle both proper newlines and literal \n
                    lines = raw.replace('\\n', '\n').splitlines()
                    for ln in lines:
                        ln = ln.strip()
                        if ln.startswith('tc-grps'): tc_grps = ln.split('=',1)[1].strip()
                        elif ln.startswith('tau_t'):  tau_t   = ln.split('=',1)[1].strip()
                        elif ln.startswith('ref_t'):  ref_t   = ln.split('=',1)[1].strip()
                    break
                except Exception: pass

        n_grps = len(tc_grps.split())
        if len(tau_t.split()) != n_grps: tau_t = ' '.join(['0.1']*n_grps)
        if len(ref_t.split()) != n_grps: ref_t = ' '.join([str(T)]*n_grps)

        ions_content = (
            ";ions.mdp\nintegrator=steep\nnsteps=0\nnstlist=1\n"
            "cutoff-scheme=Verlet\ncoulombtype=PME\nrcoulomb=1.0\nrvdw=1.0\npbc=xyz\n"
        )
        em_content = (
            f";em.mdp\nintegrator=steep\nemtol=1000.0\nemstep=0.01\n"
            f"nsteps={em_steps}\nnstlist=1\ncutoff-scheme=Verlet\n"
            f"coulombtype=PME\nrcoulomb=1.0\nrvdw=1.0\npbc=xyz\n"
        )
        nvt_content = (
            f";nvt.mdp\ndefine=-DPOSRES\nintegrator=md\ndt=0.002\nnsteps={nvt_steps}\n"
            f"nstxout=500\nnstvout=500\nnstenergy=500\nnstlog=500\ncontinuation=no\n"
            f"constraint_algorithm=lincs\nconstraints=h-bonds\nlincs_iter=1\nlincs_order=4\n"
            f"cutoff-scheme=Verlet\nnstlist=10\nrcoulomb=1.0\nrvdw=1.0\n"
            f"coulombtype=PME\npme_order=4\nfourierspacing=0.16\n"
            f"tcoupl=V-rescale\ntc-grps={tc_grps}\ntau_t={tau_t}\nref_t={ref_t}\n"
            f"pcoupl=no\npbc=xyz\nDispCorr=EnerPres\ngen_vel=yes\ngen_temp={T}\ngen_seed=-1\n"
        )
        # Use C-rescale for NPT — more stable than Parrinello-Rahman with position restraints
        npt_content = (
            f";npt.mdp\ndefine=-DPOSRES\nintegrator=md\ndt=0.002\nnsteps={npt_steps}\n"
            f"nstxout=500\nnstvout=500\nnstenergy=500\nnstlog=500\ncontinuation=yes\n"
            f"constraint_algorithm=lincs\nconstraints=h-bonds\nlincs_iter=1\nlincs_order=4\n"
            f"cutoff-scheme=Verlet\nnstlist=10\nrcoulomb=1.0\nrvdw=1.0\n"
            f"coulombtype=PME\npme_order=4\nfourierspacing=0.16\n"
            f"tcoupl=V-rescale\ntc-grps={tc_grps}\ntau_t={tau_t}\nref_t={ref_t}\n"
            f"pcoupl=C-rescale\npcoupltype=isotropic\ntau_p=2.0\nref_p={pressure}\n"
            f"compressibility=4.5e-5\nrefcoord_scaling=com\npbc=xyz\n"
            f"DispCorr=EnerPres\ngen_vel=no\n"
        )
        md_content = (
            f";md.mdp\nintegrator=md\ndt=0.002\nnsteps={md_steps}\n"
            f"nstxout-compressed=5000\nnstenergy=5000\nnstlog=5000\ncontinuation=yes\n"
            f"constraint_algorithm=lincs\nconstraints=h-bonds\nlincs_iter=1\nlincs_order=4\n"
            f"cutoff-scheme=Verlet\nnstlist=10\nrcoulomb=1.0\nrvdw=1.0\n"
            f"coulombtype=PME\npme_order=4\nfourierspacing=0.16\n"
            f"tcoupl=V-rescale\ntc-grps={tc_grps}\ntau_t={tau_t}\nref_t={ref_t}\n"
            f"pcoupl=Parrinello-Rahman\npcoupltype=isotropic\ntau_p=2.0\nref_p={pressure}\n"
            f"compressibility=4.5e-5\npbc=xyz\nDispCorr=EnerPres\ngen_vel=no\n"
        )

        for mf, mc in [("ions.mdp", ions_content), ("em.mdp", em_content),
                        ("nvt.mdp", nvt_content),  ("npt.mdp", npt_content),
                        ("md.mdp",  md_content)]:
            p = os.path.join(out, mf)
            self._write_fresh_mdp(p, mc.replace('\\n', '\n'))
            mdp[mf] = p
            self.ok(f"  Written: {mf} (nsteps overridden from UI)")
        return mdp

    def _check_lincs_explosion(self, gro_path, stage):
        """Detect if a .gro file has exploded coordinates (atoms > 100 nm from origin)."""
        try:
            with open(gro_path) as f:
                lines = f.readlines()
            n = int(lines[1].strip())
            for ln in lines[2:2+n]:
                try:
                    x, y, z = float(ln[20:28]), float(ln[28:36]), float(ln[36:44])
                    if abs(x) > 100 or abs(y) > 100 or abs(z) > 100:
                        raise RuntimeError(
                            f"{stage} trajectory exploded (atom at {x:.1f},{y:.1f},{z:.1f} nm). "
                            f"LINCS constraints failed — system is unstable. "
                            f"Increase EM steps or check topology before running {stage}.")
                except (ValueError, IndexError): continue
        except RuntimeError: raise
        except Exception: pass

    def run_all(self):
        c   = self.cfg
        src = c["src_dir"]
        out = c["outdir"]
        try:
            use_gpu = c.get("use_gpu", False)
            if use_gpu:
                job_log(self.jid, "ok",
                    f"GPU mode — mdrun will use -ntmpi 1 -gpu_id {c.get('gpu_id','0')}")
            else:
                job_log(self.jid, "info", "CPU mode — mdrun will use all available CPU threads")
            job_log(self.jid, "header",
                f"{'─'*52}\n  RUN HERE — EM → NVT → NPT → MD → PBC\n"
                f"  Source : {src}\n  Output : {out}\n{'─'*52}")
            with jobs_lock:
                if self.jid in jobs:
                    jobs[self.jid]["step_states"] = {s: "pending" for s, _ in PIPELINE_STEPS}

            os.makedirs(out, exist_ok=True)

            # Resolve ionized.gro and topol.top (copy from src if out != src)
            import shutil as _sh
            for fname in ("ionized.gro", "topol.top"):
                sp = os.path.join(src, fname)
                op = os.path.join(out, fname)
                if not os.path.exists(op) and os.path.exists(sp):
                    _sh.copy2(sp, op)
            ionized = os.path.join(out, "ionized.gro")
            topol   = os.path.join(out, "topol.top")
            if not os.path.exists(ionized) or not os.path.exists(topol):
                raise RuntimeError(
                    f"Missing ionized.gro or topol.top in {src}. "
                    "Run Prep Remote first to generate these files.")

            # Build fresh MDP files with correct step counts and C-rescale for NPT
            self.ok("Writing fresh MDP files with user-specified step counts…")
            mdp = self._build_mdp_dict(src, out, c)
            c["outdir"] = out

            T = 5
            self.prog(1, T, "Energy Minimisation")
            em_gro = self.energy_minimisation(ionized, topol, mdp)

            self.prog(2, T, f"NVT ({steps_to_time(c.get('nvt_steps',100000))})")
            nvt_gro = self.nvt_equilibration(em_gro, topol, mdp)

            self.prog(3, T, f"NPT ({steps_to_time(c.get('npt_steps',100000))})")
            npt_gro = self.npt_equilibration(nvt_gro, topol, mdp)

            self.prog(4, T, f"Production MD ({steps_to_time(c.get('md_steps',2500000))})")
            self.production_md(npt_gro, topol, mdp)

            self.prog(5, T, "PBC Correction")
            fit = self.pbc_correction(out, do_pbc=c.get("do_pbc", True))

            self.ok(f"\n✓ Simulation complete → {out}")
            job_done(self.jid, result={"outdir": out,
                "md_tpr": os.path.join(out, "md.tpr"),
                "md_edr": os.path.join(out, "md.edr"),
                "fit_xtc": fit})
        except RuntimeError as e:
            job_done(self.jid, error=str(e))
        except Exception as e:
            job_done(self.jid, error=f"Unexpected error: {e}")

def run_here_multi_worker(jid, payload):
    """Run RunHereWorker for each prepped subfolder."""
    sims       = payload.get("sims", [])
    shared_cfg = payload.get("cfg", {})
    total      = len(sims)
    all_results = []

    for idx, sim in enumerate(sims):
        if job_is_cancelled(jid): break
        name    = sim.get("name", f"sim_{idx+1}")
        src_dir = sim.get("src_dir", "")
        out_dir = sim.get("outdir", src_dir)

        if not os.path.isdir(src_dir):
            job_log(jid, "error", f"[{name}] Folder not found: {src_dir}"); continue

        job_log(jid, "header",
            f"{'═'*52}\n  {idx+1}/{total}  {name}\n  {src_dir}\n{'═'*52}")

        cfg = dict(shared_cfg)
        cfg["src_dir"] = src_dir
        cfg["outdir"]  = out_dir
        cfg.setdefault("temperature", 300)
        cfg.setdefault("em_steps",  100000)
        cfg.setdefault("nvt_steps", 100000)
        cfg.setdefault("npt_steps", 100000)
        cfg.setdefault("md_steps",  2500000)
        cfg.setdefault("do_pbc", True)
        cfg.setdefault("pressure", 1.0)

        os.makedirs(out_dir, exist_ok=True)
        sub_jid = new_job()
        with jobs_lock:
            if sub_jid in jobs:
                jobs[sub_jid]["_mirror"] = jid

        worker = RunHereWorker(cfg, sub_jid)
        worker.run_all()

        snap_r = snap(sub_jid)
        if snap_r and snap_r.get("status") == "error":
            err = next((e["msg"] for e in reversed(snap_r.get("log",[])) if e["tag"]=="error"), "unknown")
            job_log(jid, "error", f"[{name}] FAILED: {err}")
        else:
            job_log(jid, "ok", f"[{name}] ✓ Complete → {out_dir}")
            all_results.append({"name": name, "outdir": out_dir})

    job_done(jid, result={"multi": True, "results": all_results, "total": total})

# ──────────────────────────────────────────
#  ANALYSIS NDX HELPER
# ──────────────────────────────────────────
def _make_analysis_ndx(tpr, outdir, grp1, grp2):
    """
    Run gmx make_ndx on tpr and parse numeric group indices for grp1/grp2.
    Returns (ndx_path_or_None, idx1, idx2).
    """
    ndx_path = os.path.join(outdir, "_an_tmp.ndx")
    try:
        r = subprocess.run(
            f"gmx make_ndx -f {tpr} -o {ndx_path}",
            shell=True, capture_output=True, text=True,
            input="q\n", timeout=30)
        out = r.stderr + r.stdout
    except Exception:
        return None, 1, 1
    groups = {}
    for m in re.finditer(r'Group\s+(\d+)\s+\(\s*([^)]+?)\s*\)', out):
        groups[m.group(2).strip().lower()] = int(m.group(1))
    for m in re.finditer(r'^\s*(\d+)\s+([\w\-\+]+)\s*:', out, re.MULTILINE):
        groups[m.group(2).strip().lower()] = int(m.group(1))
    idx1 = groups.get(grp1.lower(), 1)
    idx2 = groups.get(grp2.lower(), 1)
    return (ndx_path if os.path.exists(ndx_path) else None), idx1, idx2

# ──────────────────────────────────────────
#  ANALYSIS WORKER
# ──────────────────────────────────────────
# Maps user-facing dropdown labels → exact GROMACS group names (case-sensitive)
_GMX_GRP_MAP = {
    "c-alpha":   "C-Alpha",
    "c_alpha":   "C-Alpha",
    "calpha":    "C-Alpha",
    "backbone":  "Backbone",
    "mainchain": "MainChain",
    "protein":   "Protein",
    "system":    "System",
    "non-water": "non-Water",
    "non_water": "non-Water",
}
def _norm_grp(name):
    """Return the canonical GROMACS group name for a user-supplied label."""
    return _GMX_GRP_MAP.get(name.lower().replace(" ", "-"), name)

def _extract_gmx_out(cmd, default_path):
    """Return the first -o / -oall / -num / -of .xvg path found in a gmx command, else default_path."""
    import re
    m = re.search(r'-(?:oall|num|of|o)\s+(\S+)', cmd)
    if m:
        p = m.group(1)
        if not p.endswith('.xvg'):
            p += '.xvg'
        return p
    return default_path

def _run_custom_cmd(jid, custom_cmd, stdin_str, xvg_path, ylabel, xlabel, tid):
    """Execute a user-edited command and return the parsed result via job_done."""
    job_log(jid, "cmd", f"$ {custom_cmd}  [custom]")
    proc = subprocess.Popen(
        custom_cmd, shell=True, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    job_set_proc(jid, proc)
    stdout, stderr = proc.communicate(input=stdin_str, timeout=3600)
    job_set_proc(jid, None)
    for line in (stderr + stdout).splitlines():
        tag = "error" if ("ERROR" in line or "Fatal" in line) else "cmd"
        job_log(jid, tag, line)
    if not os.path.exists(xvg_path):
        job_done(jid, error=f"Custom command produced no output at: {xvg_path}\n{stderr[-600:]}")
        return False
    try:
        title, _, ylabels, data = parse_xvg(xvg_path)
        job_done(jid, result={"xvg_path": xvg_path, "title": title or ylabel,
                              "xlabel": xlabel, "ylabel": ylabel,
                              "ylabels": ylabels, "data": data, "tid": tid})
        return True
    except Exception as e:
        job_done(jid, error=f"Failed to parse output XVG: {e}")
        return False

def run_analysis_worker(jid, cfg):
    tid         = cfg["tid"]
    traj        = cfg.get("traj", "")
    tpr         = cfg.get("tpr", "")
    edr         = cfg.get("edr", "")
    outdir      = cfg.get("outdir", "analysis_output")
    grp         = _norm_grp(cfg.get("grp",  "Protein"))
    grp2        = _norm_grp(cfg.get("grp2", "non-Water"))
    eterm       = cfg.get("eterm", "Potential")
    runs        = cfg.get("runs", [])
    custom_cmd  = cfg.get("custom_cmd")
    custom_stdin= cfg.get("custom_stdin")
    os.makedirs(outdir, exist_ok=True)
    sg  = grp.replace(" ", "_").replace("/", "_")

    # Multi-run: recurse for each run then return combined
    if runs and len(runs) > 1:
        all_results = []
        for ri, run in enumerate(runs):
            r_traj   = run.get("fit_xtc") or run.get("outdir", "") + "/md.xtc"
            r_tpr    = run.get("md_tpr")  or run.get("outdir", "") + "/md.tpr"
            r_edr    = run.get("md_edr")  or run.get("outdir", "") + "/md.edr"
            r_outdir = os.path.join(outdir, f"run_{ri+1}")
            os.makedirs(r_outdir, exist_ok=True)
            sub_cfg = dict(cfg, traj=r_traj, tpr=r_tpr, edr=r_edr, outdir=r_outdir, runs=[])
            sub_jid = new_job()
            run_analysis_worker(sub_jid, sub_cfg)
            sub_snap = snap(sub_jid)
            if sub_snap and sub_snap["result"]:
                all_results.append({"run_idx": ri+1, "outdir": run.get("outdir",""), **sub_snap["result"]})
            for entry in (sub_snap or {}).get("log", []):
                job_log(jid, entry["tag"], entry["msg"])
        job_done(jid, result={"multi": True, "results": all_results, "tid": tid})
        return

    # Single run — all commands use subprocess.run with input= to prevent stdin hang
    xvg_map = {
        # (gmx_cmd_no_stdin_pipe, xvg_out, ylabel, xlabel, stdin_str)
        "rmsd"      : (f"gmx rms -s {tpr} -f {traj} -o {outdir}/rmsd_{sg}.xvg -tu ns",
                       f"{outdir}/rmsd_{sg}.xvg", "RMSD (Å)", "Time (ns)", f"{grp}\n{grp}\n"),
        # gmx rmsf: asks for ONE group only (used for both fitting and fluctuation).
        # Unlike gmx rms (RMSD), it does NOT ask for a second group — sending two breaks it.
        # Official tutorial: gmx rmsf -f traj.xtc -s md.tpr -o rmsf.xvg -res → type "1" once.
        "rmsf"      : (f"gmx rmsf -s {tpr} -f {traj} -o {outdir}/rmsf_{sg}.xvg -res",
                       f"{outdir}/rmsf_{sg}.xvg", "RMSF (Å)", "Residue", f"{grp}\n"),
        "rg"        : (f"gmx gyrate -s {tpr} -f {traj} -o {outdir}/rg.xvg",
                       f"{outdir}/rg.xvg", "Rg (Å)", "Time (ns)", f"{grp}\n"),
        "hbond"     : (f"gmx hbond -s {tpr} -f {traj} -r {grp} -t {grp2} -num {outdir}/hbond.xvg",
                       f"{outdir}/hbond.xvg", "# H-bonds", "Time (ps)", ""),
        "sasa"      : (f"gmx sasa -s {tpr} -f {traj} -o {outdir}/sasa.xvg",
                       f"{outdir}/sasa.xvg", "SASA (nm²)", "Time (ns)", f"{grp}\n"),
        "energy"    : (f"gmx energy -f {edr} -o {outdir}/energy_{eterm.replace(' ','_')}.xvg",
                       f"{outdir}/energy_{eterm.replace(' ','_')}.xvg", "Energy (kJ/mol)", "Time (ps)", f"{eterm}\n0\n"),
        "dist"      : (f"gmx distance -s {tpr} -f {traj} -oall {outdir}/distance.xvg",
                       f"{outdir}/distance.xvg", "Distance (nm)", "Time (ps)", f"{grp}\n{grp2}\n"),
        "pca_proj"  : (f"gmx anaeig -s {tpr} -f {traj} -v {outdir}/eigenvec.trr -first 1 -last 2 -2d {outdir}/2dproj.xvg",
                       f"{outdir}/2dproj.xvg", "PC2 (nm)", "PC1 (nm)", f"{grp}\n{grp}\n"),
        "dssp"      : (f"gmx dssp -s {tpr} -f {traj} -num {outdir}/dssp.xvg -sel 'Protein'",
                       f"{outdir}/dssp.xvg", "Secondary Structure (%)", "Time (ps)", ""),
        "equil_pot" : (f"gmx energy -f {edr} -o {outdir}/em_potential.xvg",
                       f"{outdir}/em_potential.xvg", "Potential (kJ/mol)", "Time (ps)", "Potential\n0\n"),
        "equil_temp": (f"gmx energy -f {edr} -o {outdir}/nvt_temp.xvg",
                       f"{outdir}/nvt_temp.xvg", "Temperature (K)", "Time (ps)", "Temperature\n0\n"),
        "equil_pres": (f"gmx energy -f {edr} -o {outdir}/npt_pressure.xvg",
                       f"{outdir}/npt_pressure.xvg", "Pressure (bar)", "Time (ps)", "Pressure\n0\n"),
        "equil_dens": (f"gmx energy -f {edr} -o {outdir}/npt_density.xvg",
                       f"{outdir}/npt_density.xvg", "Density (kg/m³)", "Time (ps)", "Density\n0\n"),
    }

    # Shared helper: run a single gmx energy term (fixes cmd.split() path-with-spaces bug)
    def _run_energy_term(task, _edr=edr, _jid=jid, _outdir=outdir):
        term, stdin, xvg, ylabel = task
        cmd = f"gmx energy -f {_edr} -o {xvg}"
        job_log(_jid, "cmd", f"$ {cmd}")
        r = subprocess.run(cmd, shell=True, input=stdin, capture_output=True, text=True)
        for line in (r.stderr + r.stdout).splitlines():
            if line.strip(): job_log(_jid, "info", line)
        if not os.path.exists(xvg):
            err_msg = r.stderr[-300:] if r.stderr else "No output file created"
            job_log(_jid, "error", f"{term}: {err_msg}")
            return {"term": term, "error": err_msg}
        try:
            _, _, ylabels, data = parse_xvg(xvg)
            if data and len(data) > 1 and data[1]:
                d = data[1]
                job_log(_jid, "ok", f"{term}: last={d[-1]:.3f}, avg={sum(d)/len(d):.3f}, min={min(d):.3f}, max={max(d):.3f}")
            return {"term": term, "title": term, "xlabel": "Time (ps)",
                    "ylabel": ylabel, "ylabels": ylabels, "data": data, "xvg_path": xvg}
        except Exception as ex:
            job_log(_jid, "error", f"{term} parse error: {ex}")
            return {"term": term, "error": str(ex)}

    # ── System Stability: run all 4 energy terms, return 2×2 grid ──
    if tid == "sys_stab":
        import concurrent.futures
        tasks = [
            ("Temperature", "Temperature\n0\n", f"{outdir}/stab_temperature.xvg", "Temperature (K)"),
            ("Pressure",    "Pressure\n0\n",    f"{outdir}/stab_pressure.xvg",    "Pressure (bar)"),
            ("Density",     "Density\n0\n",     f"{outdir}/stab_density.xvg",     "Density (kg/m³)"),
            ("Total-Energy","Total-Energy\n0\n",f"{outdir}/stab_energy.xvg",      "Energy (kJ/mol)"),
        ]
        job_log(jid, "info", "Running System Stability (Temperature, Pressure, Density, Energy)…")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            panels = list(ex.map(_run_energy_term, tasks))
        errors = [p for p in panels if "error" in p]
        if errors:
            for e in errors: job_log(jid, "warn", f"{e['term']}: {e['error'][:200]}")
        ok = [p for p in panels if "error" not in p]
        if not ok:
            job_done(jid, error="All stability analyses failed. Check EDR path and that gmx is available."); return
        table = [[p["term"], f"{p['data'][1][-1]:.3f}" if p.get("data") and len(p["data"]) > 1 and p["data"][1] else "0",
                 f"{sum(p['data'][1])/len(p['data'][1]):.3f}" if p.get("data") and len(p["data"]) > 1 and p["data"][1] else "0"] for p in ok]
        job_log(jid, "ok", f"System Stability complete — {len(ok)}/4 panels")
        job_done(jid, result={"sys_stab": True, "panels": panels, "table": table}); return

    # ── Equilibration Analysis: run all 4 (Potential, Temperature, Pressure, Density) ──
    if tid == "equil_all":
        import concurrent.futures
        tasks = [
            ("Potential",   "Potential\n0\n",   f"{outdir}/em_potential.xvg",  "Potential (kJ/mol)"),
            ("Temperature", "Temperature\n0\n", f"{outdir}/nvt_temp.xvg",      "Temperature (K)"),
            ("Pressure",    "Pressure\n0\n",    f"{outdir}/npt_pressure.xvg",  "Pressure (bar)"),
            ("Density",     "Density\n0\n",     f"{outdir}/npt_density.xvg",   "Density (kg/m³)"),
        ]
        job_log(jid, "info", "Running Equilibration Analysis (Potential, Temperature, Pressure, Density)…")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            panels = list(ex.map(_run_energy_term, tasks))
        errors = [p for p in panels if "error" in p]
        if errors:
            for e in errors: job_log(jid, "warn", f"{e['term']}: {e['error'][:200]}")
        ok = [p for p in panels if "error" not in p]
        if not ok:
            job_done(jid, error="All equilibration analyses failed. Check EDR path."); return
        table = [[p["term"], f"{p['data'][1][-1]:.3f}" if p.get("data") and len(p["data"]) > 1 and p["data"][1] else "0",
                 f"{sum(p['data'][1])/len(p['data'][1]):.3f}" if p.get("data") and len(p["data"]) > 1 and p["data"][1] else "0"] for p in ok]
        job_log(jid, "ok", f"Equilibration Analysis complete — {len(ok)}/4 panels")
        job_done(jid, result={"equil_all": True, "panels": panels, "table": table}); return

    if tid not in xvg_map and tid not in ["dist", "equil_all", "sys_stab", "pca", "fel"]:
        job_done(jid, error=f"Unknown tool: {tid}"); return

    # ── Distance: needs COM-based pair selection ──────────────────
    if tid == "dist":
        # If the user supplied a custom command, run it directly
        if custom_cmd:
            actual_xvg   = _extract_gmx_out(custom_cmd, f"{outdir}/distance.xvg")
            actual_stdin = (custom_stdin.replace("\\n", "\n") + "\n") if custom_stdin is not None else ""
            _run_custom_cmd(jid, custom_cmd, actual_stdin, actual_xvg, "Distance (nm)", "Time (ps)", tid)
            return
        ndx_path, idx1, idx2 = _make_analysis_ndx(tpr, outdir, grp, grp2)
        sel = f"com of group {idx1} plus com of group {idx2}"
        xvg_path = f"{outdir}/distance.xvg"
        cmd = (f"gmx distance -s {tpr} -f {traj} -oall {xvg_path}"
               f" -n {ndx_path} -select '{sel}'"
               if ndx_path else
               f"gmx distance -s {tpr} -f {traj} -oall {xvg_path}"
               f" -select '{sel}'")
        job_log(jid, "cmd", f"$ {cmd}")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=3600)
        for line in ((r.stderr or "") + (r.stdout or "")).splitlines():
            tag = "error" if ("ERROR" in line or "Fatal" in line) else "cmd"
            job_log(jid, tag, line)
        if not os.path.exists(xvg_path):
            job_done(jid, error=f"Output not created: {xvg_path}\n{(r.stderr or '')[-500:]}"); return
        ylabel, xlabel = "Distance (nm)", "Time (ps)"
        try:
            title, _, ylabels, data = parse_xvg(xvg_path)
            job_done(jid, result={"xvg_path": xvg_path, "title": title or ylabel,
                                  "xlabel": xlabel, "ylabel": ylabel,
                                  "ylabels": ylabels, "data": data, "tid": tid})
        except Exception as e:
            job_done(jid, error=f"Failed to parse XVG: {e}")
        return

    # pca and fel have their own dedicated handler blocks further below;
    # they are NOT in xvg_map so must not reach the xvg_map[tid] lookup.
    if tid in ("pca", "fel"):
        cmd = xvg_path = ylabel = xlabel = stdin_str = None  # unused; blocks below handle everything
    else:
        cmd, xvg_path, ylabel, xlabel, stdin_str = xvg_map[tid]
        # Override with user-edited command (session-only; resets on server restart)
        if custom_cmd:
            cmd = custom_cmd
            xvg_path = _extract_gmx_out(custom_cmd, xvg_path)   # track user's output path
            job_log(jid, "cmd", f"$ {cmd}  [custom]")
        else:
            job_log(jid, "cmd", f"$ {cmd}")
        if custom_stdin is not None:
            stdin_str = custom_stdin.replace("\\n", "\n") + "\n"

    # ── H-bond: three-stage fallback ─────────────────────────────
    if tid == "hbond":
        # If the user supplied a custom command, run it directly
        if custom_cmd:
            actual_xvg  = _extract_gmx_out(custom_cmd, xvg_path)
            actual_stdin = (custom_stdin.replace("\\n", "\n") + "\n") if custom_stdin is not None else stdin_str
            _run_custom_cmd(jid, custom_cmd, actual_stdin, actual_xvg, ylabel, xlabel, tid)
            return
        # Always build ndx first so all stages can use it
        ndx_path, idx1, idx2 = _make_analysis_ndx(tpr, outdir, grp, grp2)
        r = None

        # Stage 1: gmx hbond with index file + stdin group selection
        cmd_s1 = (f"gmx hbond -s {tpr} -f {traj} -n {ndx_path} -num {xvg_path}"
                  if ndx_path else
                  f"gmx hbond -s {tpr} -f {traj} -num {xvg_path}")
        job_log(jid, "cmd", f"$ {cmd_s1}")
        _p = subprocess.Popen(cmd_s1, shell=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        job_set_proc(jid, _p)
        _out, _err = _p.communicate(input=f"{idx1}\n{idx2}\n", timeout=3600)
        job_set_proc(jid, None)
        r = type('R', (), {'returncode': _p.returncode, 'stdout': _out, 'stderr': _err})()
        if r.returncode != 0 or not os.path.exists(xvg_path):
            # Stage 2: gmx hbond-legacy (GROMACS 2023+)
            cmd_s2 = (f"gmx hbond-legacy -s {tpr} -f {traj} -n {ndx_path} -num {xvg_path}"
                      if ndx_path else
                      f"gmx hbond-legacy -s {tpr} -f {traj} -num {xvg_path}")
            job_log(jid, "cmd", f"$ {cmd_s2}")
            _p2 = subprocess.Popen(cmd_s2, shell=True, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            job_set_proc(jid, _p2)
            _out2, _err2 = _p2.communicate(input=f"{idx1}\n{idx2}\n", timeout=3600)
            job_set_proc(jid, None)
            r = type('R', (), {'returncode': _p2.returncode, 'stdout': _out2, 'stderr': _err2})()
        if r.returncode != 0 or not os.path.exists(xvg_path):
            # Stage 3: selection-based syntax (newer gmx builds)
            std_grps = {"Protein", "System", "non-Water", "Backbone", "MainChain"}
            sel1 = grp if grp in std_grps else f"resname {grp}"
            sel2 = grp2 if grp2 in std_grps else f"resname {grp2}"
            cmd_s3 = (f"gmx hbond -s {tpr} -f {traj} -num {xvg_path}"
                      f" -select1 '{sel1}' -select2 '{sel2}'")
            job_log(jid, "cmd", f"$ {cmd_s3}")
            _p3 = subprocess.Popen(cmd_s3, shell=True, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            job_set_proc(jid, _p3)
            _out3, _err3 = _p3.communicate(timeout=3600)
            job_set_proc(jid, None)
            r = type('R', (), {'returncode': _p3.returncode, 'stdout': _out3, 'stderr': _err3})()
        for line in ((r.stderr or "") + (r.stdout or "")).splitlines():
            tag = "error" if ("ERROR" in line or "Fatal" in line) else "cmd"
            job_log(jid, tag, line)
        if not os.path.exists(xvg_path):
            job_done(jid, error=f"gmx hbond failed (all 3 stages).\n{(r.stderr or '')[-800:]}"); return
        try:
            title, _, ylabels, data = parse_xvg(xvg_path)
            job_done(jid, result={"xvg_path": xvg_path, "title": title or ylabel,
                                  "xlabel": xlabel, "ylabel": ylabel,
                                  "ylabels": ylabels, "data": data, "tid": tid})
        except Exception as e:
            job_done(jid, error=f"Failed to parse XVG: {e}")
        return

    # ── PCA Conformational Clustering: covar → anaeig 2D → KMeans ──
    if tid == "pca":
        n_clusters = max(2, min(8, int(cfg.get("n_clusters", 3))))
        _stdin = f"{grp}\n{grp}\n"
        ev_xvg  = f"{outdir}/eigenval.xvg"
        ev_trr  = f"{outdir}/eigenvec.trr"
        proj_xvg = f"{outdir}/2dproj.xvg"

        # Step 1: covar → eigenvalues + eigenvectors
        covar_cmd = (f"gmx covar -s {tpr} -f {traj} "
                     f"-o {ev_xvg} -v {ev_trr} -last 3 -nofit")
        job_log(jid, "cmd", f"$ {covar_cmd}")
        _pc = subprocess.Popen(covar_cmd, shell=True, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        job_set_proc(jid, _pc)
        _co, _ce = _pc.communicate(input=_stdin, timeout=1800)
        job_set_proc(jid, None)
        for line in (_ce + _co).splitlines():
            job_log(jid, "error" if ("ERROR" in line or "Fatal" in line) else "cmd", line)
        if not os.path.exists(ev_trr):
            job_done(jid, error=f"gmx covar failed — eigenvec.trr not created.\n{_ce[-500:]}"); return

        # Step 2: anaeig → PC1/PC2 2D projection
        anaeig_cmd = (f"gmx anaeig -s {tpr} -f {traj} "
                      f"-v {ev_trr} -first 1 -last 2 -2d {proj_xvg}")
        job_log(jid, "cmd", f"$ {anaeig_cmd}")
        _pa = subprocess.Popen(anaeig_cmd, shell=True, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        job_set_proc(jid, _pa)
        _ao, _ae = _pa.communicate(input=_stdin, timeout=1800)
        job_set_proc(jid, None)
        for line in (_ae + _ao).splitlines():
            job_log(jid, "error" if ("ERROR" in line or "Fatal" in line) else "cmd", line)
        if not os.path.exists(proj_xvg):
            job_done(jid, error=f"gmx anaeig failed — 2dproj.xvg not created.\n{_ae[-500:]}"); return

        # Step 3: launch PCA.py (external addon) to generate the scatter plot
        #         PCA.py <xvg_path> <outdir>  →  prints JSON with pc1, pc2, plot_png
        pca_addon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PCA.py")
        pca_cmd   = [sys.executable, pca_addon, proj_xvg, outdir]
        job_log(jid, "cmd", f"$ {' '.join(pca_cmd)}")
        try:
            _pca_proc = subprocess.run(
                pca_cmd, capture_output=True, text=True, timeout=120
            )
            _pca_json_line = _pca_proc.stdout.strip().splitlines()[-1] if _pca_proc.stdout.strip() else "{}"
            _pca_out  = json.loads(_pca_json_line)
        except Exception as _pca_err:
            job_done(jid, error=f"PCA.py subprocess failed: {_pca_err}"); return

        if "error" in _pca_out:
            job_done(jid, error=f"PCA.py error: {_pca_out['error']}"); return

        pc1      = _pca_out.get("pc1", [])
        pc2      = _pca_out.get("pc2", [])
        plot_png = _pca_out.get("plot_png")
        n_frames = _pca_out.get("n_frames", len(pc1))

        if not pc1 or not pc2:
            job_done(jid, error="PCA.py returned empty PC arrays — check 2dproj.xvg"); return

        if plot_png:
            job_log(jid, "ok", f"PCA scatter plot → {plot_png}")

        # Step 4: KMeans clustering (sklearn preferred, pure-Python fallback)
        def _py_kmeans(xs, ys, k, max_iter=300, n_init=10):
            import random, math
            pts = list(zip(xs, ys)); n = len(pts)
            best_labels = list(range(n)); best_inertia = float('inf')
            for _ in range(n_init):
                centers = random.sample(pts, k); labels = [0]*n
                for _it in range(max_iter):
                    nl = [min(range(k), key=lambda c: math.hypot(p[0]-centers[c][0], p[1]-centers[c][1])) for p in pts]
                    if nl == labels: break
                    labels = nl
                    centers = [((sum(pts[i][0] for i,l in enumerate(labels) if l==ki) or 0) /
                                max(1, sum(1 for l in labels if l==ki)),
                                (sum(pts[i][1] for i,l in enumerate(labels) if l==ki) or 0) /
                                max(1, sum(1 for l in labels if l==ki)))
                               for ki in range(k)]
                inertia = sum(math.hypot(pts[i][0]-centers[labels[i]][0],
                                         pts[i][1]-centers[labels[i]][1])**2 for i in range(n))
                if inertia < best_inertia: best_inertia = inertia; best_labels = list(labels)
            ctrs = [[(sum(pts[i][0] for i,l in enumerate(best_labels) if l==ki) /
                      max(1, sum(1 for l in best_labels if l==ki))),
                     (sum(pts[i][1] for i,l in enumerate(best_labels) if l==ki) /
                      max(1, sum(1 for l in best_labels if l==ki)))]
                    for ki in range(k)]
            return best_labels, ctrs

        try:
            from sklearn.cluster import KMeans as _SKM
            import numpy as _np
            _X = _np.column_stack([pc1, pc2])
            _km = _SKM(n_clusters=n_clusters, random_state=42, n_init=10)
            labels  = _km.fit_predict(_X).tolist()
            centers = _km.cluster_centers_.tolist()
            counts  = {int(l): int((_np.array(labels)==l).sum()) for l in range(n_clusters)}
            job_log(jid, "ok", f"KMeans (sklearn) k={n_clusters}, frames per cluster: {counts}")
        except ImportError:
            labels, centers = _py_kmeans(pc1, pc2, n_clusters)
            job_log(jid, "ok", f"KMeans (built-in) k={n_clusters} — install scikit-learn for faster clustering")

        # Step 5: explained variance from eigenval.xvg
        explained = []
        if os.path.exists(ev_xvg):
            _, _, _, ev_d = parse_xvg(ev_xvg)
            if ev_d and len(ev_d) >= 2:
                vals  = ev_d[1]
                total = sum(vals) if vals else 1
                explained = [round(v / total * 100, 1) for v in vals[:3]]

        job_done(jid, result={
            "pca_clusters": True, "tid": "pca",
            "pc1": pc1, "pc2": pc2,
            "labels": labels, "centers": centers,
            "n_clusters": n_clusters, "explained": explained,
            "n_frames": n_frames, "xvg_path": proj_xvg,
            **( {"plot_png": plot_png} if plot_png else {} ),
        })
        return

    # ── FEL: Free Energy Landscape via KDE — calls FEL.py (external addon) ──
    if tid == "fel":
        proj_xvg  = f"{outdir}/2dproj.xvg"
        _stdin    = f"{grp}\n{grp}\n"
        ev_xvg    = f"{outdir}/eigenval.xvg"
        ev_trr    = f"{outdir}/eigenvec.trr"

        # Step 1: covar (only if eigenvec.trr missing)
        if not os.path.exists(ev_trr):
            covar_cmd = (f"gmx covar -s {tpr} -f {traj} "
                         f"-o {ev_xvg} -v {ev_trr} -last 3 -nofit")
            job_log(jid, "cmd", f"$ {covar_cmd}  (pre-req for FEL)")
            _cv = subprocess.Popen(covar_cmd, shell=True, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            job_set_proc(jid, _cv)
            _co, _ce = _cv.communicate(input=_stdin, timeout=1800)
            job_set_proc(jid, None)
            for line in (_ce + _co).splitlines():
                job_log(jid, "error" if ("ERROR" in line or "Fatal" in line) else "cmd", line)
            if not os.path.exists(ev_trr):
                job_done(jid, error=f"gmx covar failed — eigenvec.trr not created.\n{_ce[-500:]}"); return

        # Step 2: anaeig → 2D projection (only if 2dproj.xvg missing)
        if not os.path.exists(proj_xvg):
            anaeig_cmd = (f"gmx anaeig -s {tpr} -f {traj} "
                          f"-v {ev_trr} -first 1 -last 2 -2d {proj_xvg}")
            job_log(jid, "cmd", f"$ {anaeig_cmd}")
            _pa = subprocess.Popen(anaeig_cmd, shell=True, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            job_set_proc(jid, _pa)
            _ao, _ae = _pa.communicate(input=_stdin, timeout=1800)
            job_set_proc(jid, None)
            for line in (_ae + _ao).splitlines():
                job_log(jid, "error" if ("ERROR" in line or "Fatal" in line) else "cmd", line)
            if not os.path.exists(proj_xvg):
                job_done(jid, error=f"gmx anaeig failed — 2dproj.xvg not created.\n{_ae[-500:]}"); return

        # Step 3: call FEL.py (external addon) — generates plot + finds minimum
        fel_addon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FEL.py")
        _tpc1 = cfg.get("target_pc1")  # may be None (auto)
        _tpc2 = cfg.get("target_pc2")  # may be None (auto)
        fel_cmd = [sys.executable, fel_addon, proj_xvg, outdir]
        if _tpc1 is not None:
            fel_cmd += [str(_tpc1), str(_tpc2 if _tpc2 is not None else _tpc1)]
        job_log(jid, "cmd", f"$ {' '.join(fel_cmd)}")
        try:
            _fel_proc = subprocess.run(
                fel_cmd, capture_output=True, text=True, timeout=180)
            _fel_line = _fel_proc.stdout.strip().splitlines()[-1] if _fel_proc.stdout.strip() else "{}"
            _fel_out  = json.loads(_fel_line)
        except Exception as _fe:
            job_done(jid, error=f"FEL.py subprocess failed: {_fe}"); return

        if "error" in _fel_out:
            job_done(jid, error=f"FEL.py error: {_fel_out['error']}"); return

        if _fel_out.get("plot_png"):
            job_log(jid, "ok", f"FEL plot → {_fel_out['plot_png']}")
        job_log(jid, "ok",
                f"FEL minimum: PC1={_fel_out.get('fel_min_pc1',0):.3f}  "
                f"PC2={_fel_out.get('fel_min_pc2',0):.3f}")
        job_log(jid, "ok",
                f"Closest frame: #{_fel_out.get('frame_idx','?')}  "
                f"PC1={_fel_out.get('frame_pc1',0):.3f}  "
                f"PC2={_fel_out.get('frame_pc2',0):.3f}")

        job_done(jid, result={
            "fel_result":  True,
            "tid":         "fel",
            "plot_png":    _fel_out.get("plot_png"),
            "txt_path":    _fel_out.get("txt_path"),
            "xvg_path":    proj_xvg,
            "n_frames":    _fel_out.get("n_frames", 0),
            "fel_min_pc1": _fel_out.get("fel_min_pc1"),
            "fel_min_pc2": _fel_out.get("fel_min_pc2"),
            "frame_idx":   _fel_out.get("frame_idx"),
            "frame_pc1":   _fel_out.get("frame_pc1"),
            "frame_pc2":   _fel_out.get("frame_pc2"),
        })
        return

    if tid == "pca_proj":
        # Pre-requisite calculation of eigenvectors using gmx covar
        eigenvec_path = f"{outdir}/eigenvec.trr"
        if not os.path.exists(eigenvec_path):
            covar_cmd = f"gmx covar -s {tpr} -f {traj} -o {outdir}/eigenval.xvg -v {eigenvec_path} -last 3 -nofit"
            job_log(jid, "cmd", f"$ {covar_cmd} (pre-requisite for PCA 2D projection)")
            proc_covar = subprocess.Popen(
                covar_cmd, shell=True, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            job_set_proc(jid, proc_covar)
            covar_out, covar_err = proc_covar.communicate(input=stdin_str, timeout=1800)
            job_set_proc(jid, None)
            for line in (covar_err + covar_out).splitlines():
                tag = "error" if ("ERROR" in line or "Fatal" in line) else "cmd"
                job_log(jid, tag, line)
            if not os.path.exists(eigenvec_path):
                job_done(jid, error=f"Pre-requisite PCA: Eigenvalues failed to create {eigenvec_path}.\n{covar_err[-500:]}")
                return

    try:
        # Use Popen so job_cancel() can kill the process via job_set_proc()
        proc = subprocess.Popen(
            cmd, shell=True, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        job_set_proc(jid, proc)

        stdout, stderr = proc.communicate(input=stdin_str, timeout=3600)

        # Unregister proc after it finishes
        job_set_proc(jid, None)

        if job_is_cancelled(jid):
            job_done(jid, error="Cancelled by user"); return

        for line in (stderr + stdout).splitlines():
            tag = "error" if ("ERROR" in line or "Fatal" in line) else "cmd"
            job_log(jid, tag, line)

        if not os.path.exists(xvg_path):
            job_done(jid, error=f"Output not created: {xvg_path}\n{stderr[-600:]}"); return

        title, _, ylabels, data = parse_xvg(xvg_path)
        if len(data) < 2:
            try:
                with open(xvg_path, errors='replace') as _f: sample = _f.read(600)
            except Exception: sample = '(unreadable)'
            job_done(jid, error='XVG created but has no plottable data. File: ' + xvg_path + ' Sample: ' + sample[:300])
            return
        # Convert nm → Å for structural tools
        if tid in {"rmsd", "rmsf", "rg"} and len(data) >= 2:
            data = [data[0]] + [[v * 10.0 for v in col] for col in data[1:]]
        # DSSP: group SS types → Coil/Turns/Sheets/Helices, convert counts → %
        if tid == "dssp" and len(data) >= 2:
            HELIX = {'h','g','i','a-helix','alpha-helix','3-helix','310-helix','5-helix','pi-helix'}
            SHEET = {'e','b','b-sheet','beta-sheet','b-bridge','beta-bridge','strand'}
            TURN  = {'t','s','turn','bend'}
            nf = len(data[0])
            bkts = {k: [0.0]*nf for k in ('Helices','Sheets','Turns','Coil')}
            for i, lbl in enumerate(ylabels):
                col = data[i+1] if i+1 < len(data) else []
                ll  = lbl.lower().strip().strip('"')
                if ll in HELIX or 'helix' in ll:        cat = 'Helices'
                elif ll in SHEET or any(k in ll for k in ('sheet','bridge','strand')): cat = 'Sheets'
                elif ll in TURN  or any(k in ll for k in ('turn','bend')):             cat = 'Turns'
                else:                                                                   cat = 'Coil'
                for j, v in enumerate(col):
                    if j < nf: bkts[cat][j] += v
            totals = [sum(bkts[c][j] for c in bkts) for j in range(nf)]
            data = [data[0]] + [
                [(bkts[cat][j]/totals[j]*100) if totals[j] > 0 else 0.0 for j in range(nf)]
                for cat in ('Coil','Turns','Sheets','Helices')
            ]
            ylabels = ['Coil','Turns','Sheets','Helices']
            ylabel  = 'Secondary Structure (%)'
        # ── DSSP matplotlib stackplot ─────────────────────────────
        plot_png = None
        if tid == "dssp" and len(data) >= 5:
            plot_png = _plot_dssp_stacked(
                data[0], data[1], data[2], data[3], data[4], outdir)
            if plot_png:
                job_log(jid, "ok", f"DSSP plot saved → {plot_png}")
        job_done(jid, result={
            "xvg_path": xvg_path, "title": title or ylabel,
            "xlabel": xlabel, "ylabel": ylabel, "ylabels": ylabels,
            "data": data, "tid": tid,
            **({"plot_png": plot_png} if plot_png else {}),
        })
    except subprocess.TimeoutExpired:
        try: proc.kill()
        except: pass
        job_done(jid, error="Analysis timed out (>1 h)")
    except Exception as e:
        job_done(jid, error=f"Analysis failed: {e}")

# ──────────────────────────────────────────
#  TK FILE PICKERS
# ──────────────────────────────────────────
_tk_lock = threading.Lock()

def _tk_pick_file(filetypes):
    with _tk_lock:
        q2 = queue.Queue()
        def _run():
            try:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk(); root.withdraw(); root.lift()
                try: root.attributes("-topmost", True)
                except: pass
                path = filedialog.askopenfilename(parent=root, filetypes=filetypes)
                root.destroy(); q2.put(path or "")
            except: q2.put("")
        t = threading.Thread(target=_run, daemon=True); t.start(); t.join(timeout=120)
        try: return q2.get_nowait()
        except queue.Empty: return ""

def _tk_pick_dir():
    with _tk_lock:
        q2 = queue.Queue()
        def _run():
            try:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk(); root.withdraw(); root.lift()
                try: root.attributes("-topmost", True)
                except: pass
                path = filedialog.askdirectory(parent=root)
                root.destroy(); q2.put(path or "")
            except: q2.put("")
        t = threading.Thread(target=_run, daemon=True); t.start(); t.join(timeout=120)
        try: return q2.get_nowait()
        except queue.Empty: return ""

# ──────────────────────────────────────────
#  HTML
# ──────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>GROMACS MD Pipeline</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#faf7ff;--card:#fff;
  --border:#d8cfef;--border-md:#b9a8e0;
  --accent:#7c3aed;--accent-dk:#5b21b6;--accent-lt:#f5f3ff;
  --green:#059669;--green-lt:#ecfdf5;
  --red:#dc2626;--red-lt:#fef2f2;
  --amber:#d97706;--amber-lt:#fef3c7;
  --text:#1a0a3a;--text-md:#4a3070;--text-sm:#7c5ea8;--text-xs:#a88ccc;
  --mono:'DM Mono',monospace;--sans:'DM Sans',sans-serif;
  --sh:0 2px 10px rgba(100,50,200,.08);
}
body{background:var(--bg);color:var(--text);font-family:var(--sans);font-size:14px;line-height:1.55;min-height:100vh}
body::before{content:'';position:fixed;inset:0;z-index:0;pointer-events:none;
  background-image:radial-gradient(circle,#c4b5fd 1px,transparent 1px);
  background-size:28px 28px;opacity:.12}
.shell{position:relative;z-index:1;max-width:1140px;margin:0 auto;padding:28px 20px 80px}
header{display:flex;align-items:center;gap:14px;margin-bottom:24px}
.logo{width:44px;height:44px;border-radius:12px;flex-shrink:0;
  background:linear-gradient(135deg,#7c3aed,#a78bfa);
  display:grid;place-items:center;color:#fff;font-size:22px;
  box-shadow:0 4px 14px rgba(124,58,237,.35)}
header h1{font-size:1.25rem;font-weight:700;letter-spacing:-.02em}
header h1 span{color:var(--accent)}
.badge{margin-left:auto;font-family:var(--mono);font-size:.62rem;background:var(--accent-lt);
  color:var(--accent);border:1px solid #c4b5fd;border-radius:20px;padding:3px 10px}
.tabbar{display:flex;gap:0;margin-bottom:20px;background:var(--card);
  border:1px solid var(--border);border-radius:12px;padding:5px;box-shadow:var(--sh)}
.tab{padding:9px 20px;border-radius:8px;border:none;cursor:pointer;
  background:transparent;font-family:var(--sans);font-size:.8rem;font-weight:600;
  color:var(--text-sm);transition:.16s;white-space:nowrap}
.tab.active{background:var(--accent);color:#fff;box-shadow:0 2px 8px rgba(124,58,237,.3)}
.tab:hover:not(.active){background:var(--accent-lt);color:var(--accent)}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;
  padding:16px 18px;margin-bottom:12px;box-shadow:var(--sh)}
.card-title{font-size:.67rem;font-weight:700;letter-spacing:.1em;color:var(--text-xs);
  text-transform:uppercase;margin-bottom:12px;display:flex;align-items:center;gap:7px}
.card-title .dot{width:6px;height:6px;border-radius:50%;background:var(--accent)}
label{display:block;font-size:.71rem;font-weight:600;color:var(--text-sm);margin-bottom:4px;letter-spacing:.03em}
input[type=text],input[type=number],select{
  width:100%;background:var(--bg);border:1.5px solid var(--border);
  border-radius:7px;padding:7px 10px;color:var(--text);
  font-family:var(--mono);font-size:.79rem;outline:none;
  transition:border .15s;-moz-appearance:textfield}
input::-webkit-outer-spin-button,input::-webkit-inner-spin-button{-webkit-appearance:none}
input:focus,select:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(124,58,237,.12);background:#fff}
input::placeholder{color:var(--text-xs);font-family:var(--sans);font-size:.77rem}
.file-row{display:flex;gap:7px}.file-row input{flex:1;min-width:0}
.fg{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.fg.three{grid-template-columns:1fr 1fr 1fr}
.fg.four{grid-template-columns:1fr 1fr 1fr 1fr}
.span2{grid-column:span 2}
@media(max-width:700px){.fg,.fg.three,.fg.four{grid-template-columns:1fr}.span2{grid-column:span 1}}
.btn{font-family:var(--sans);font-size:.8rem;font-weight:600;
  padding:8px 18px;border-radius:8px;border:none;cursor:pointer;transition:.16s;
  display:inline-flex;align-items:center;gap:7px}
.btn-primary{background:var(--accent);color:#fff;box-shadow:0 2px 8px rgba(124,58,237,.28)}
.btn-primary:hover{background:var(--accent-dk)}
.btn-primary:disabled{opacity:.42;cursor:not-allowed}
.btn-ghost{background:#fff;color:var(--text-md);border:1.5px solid var(--border)}
.btn-ghost:hover{border-color:var(--accent);color:var(--accent);background:var(--accent-lt)}
.btn-green{background:var(--green);color:#fff;box-shadow:0 2px 8px rgba(5,150,105,.22)}
.btn-green:hover{background:#047857}
.btn-green:disabled{opacity:.42;cursor:not-allowed}
.btn-danger{background:var(--red-lt);color:var(--red);border:1.5px solid #fca5a5}
.btn-danger:hover{background:#fee2e2}
.btn-sm{padding:5px 11px;font-size:.71rem}
.btn-dl{background:var(--accent-lt);color:var(--accent);border:1.5px solid #c4b5fd}
.btn-dl:hover{background:#ede9fe}
/* Timeline */
.timeline{display:flex;flex-direction:column}
.tl-item{display:flex;align-items:center;position:relative;padding-bottom:8px}
.tl-item:not(:last-child)::after{content:'';position:absolute;left:14px;top:30px;
  width:2px;height:calc(100% - 6px);background:var(--border);z-index:0}
.tl-dot{width:28px;height:28px;border-radius:50%;flex-shrink:0;
  display:grid;place-items:center;font-size:.8rem;font-weight:700;
  border:2.5px solid var(--border);background:#fff;color:var(--text-xs);
  position:relative;z-index:1;transition:.3s}
.tl-dot.pending{border-color:#c4b5fd;background:#faf7ff;color:#a88ccc}
.tl-dot.running{border-color:var(--amber);background:var(--amber-lt);color:var(--amber);animation:tlp .9s infinite}
.tl-dot.done{border-color:var(--green);background:var(--green-lt);color:var(--green)}
.tl-dot.error{border-color:var(--red);background:var(--red-lt);color:var(--red)}
@keyframes tlp{0%,100%{box-shadow:0 0 0 0 rgba(217,119,6,.4)}50%{box-shadow:0 0 0 5px rgba(217,119,6,0)}}
@keyframes tl-spin{to{transform:rotate(360deg)}}
.tl-dot.running .tl-icon{display:inline-block;animation:tl-spin .7s linear infinite}
.tl-label{margin-left:10px;font-size:.75rem;font-weight:500;color:var(--text-md);transition:.3s}
.tl-label.running{color:var(--amber);font-weight:700}
.tl-label.done{color:var(--green)}
.tl-label.error{color:var(--red)}
.tl-label.pending{color:var(--text-xs)}
/* Timeline legend */
.tl-legend{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:8px;padding:5px 8px;
  background:var(--bg);border:1px solid var(--border);border-radius:7px}
.tl-legend-item{display:flex;align-items:center;gap:4px;font-size:.63rem;color:var(--text-sm);font-weight:500}
.tl-legend-swatch{width:14px;height:14px;border-radius:50%;display:grid;place-items:center;
  font-size:.56rem;font-weight:800;border:2px solid}
.tl-legend-swatch.pending{border-color:#c4b5fd;background:#faf7ff;color:#a88ccc}
.tl-legend-swatch.running{border-color:var(--amber);background:var(--amber-lt);color:var(--amber)}
.tl-legend-swatch.done{border-color:var(--green);background:var(--green-lt);color:var(--green)}
.tl-legend-swatch.error{border-color:var(--red);background:var(--red-lt);color:var(--red)}
/* Progress */
.prog-label{font-size:.72rem;color:var(--text-sm);margin-bottom:4px}
.prog-bar{height:8px;background:#e9e3f8;border-radius:4px;overflow:hidden}
.prog-fill{height:100%;background:var(--accent);border-radius:4px;transition:width .4s}
/* Console */
.console{background:#0a0520;border:1.5px solid #2d1b69;border-radius:10px;
  padding:12px 16px;font-family:var(--mono);font-size:.72rem;line-height:1.75;
  color:#c4b5fd;min-height:140px;max-height:320px;
  overflow-y:auto;white-space:pre-wrap;word-break:break-all}
.console .err{color:#f87171;font-weight:500}
.console .warn{color:#fbbf24}
.console .ok{color:#4ade80;font-weight:600}
.console .cmd{color:#7c6caa}
.console .hdr{color:#a78bfa;font-weight:600}
.console .quote{color:#c084fc;font-style:italic}
.pane{display:none}.pane.active{display:block}
.sec{font-size:.64rem;letter-spacing:.12em;text-transform:uppercase;
  color:var(--text-xs);font-weight:600;margin:12px 0 7px;
  display:flex;align-items:center;gap:10px}
.sec::after{content:'';flex:1;height:1px;background:var(--border)}
.action-bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;
  margin-top:14px;padding-top:12px;border-top:1px solid var(--border)}
/* Mol tiles */
.mol-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin-top:8px}
.mol-tile{border:2px solid var(--border);border-radius:9px;padding:9px 11px;
  cursor:pointer;transition:.18s;background:#fff}
.mol-tile.selected.ligand-role{border-color:var(--accent);background:var(--accent-lt)}
.mol-tile.selected.cofactor-role{border-color:#0891b2;background:#e0f7fa}
.mol-tile:not(.selected){opacity:.5}
.mol-name{font-weight:700;font-size:.88rem}
.mol-badge{font-size:.6rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em;
  padding:2px 7px;border-radius:10px;background:var(--border);color:var(--text-xs);
  display:inline-block;margin-left:6px;vertical-align:middle}
.mol-tile.selected.ligand-role .mol-badge{background:var(--accent);color:#fff}
.mol-tile.selected.cofactor-role .mol-badge{background:#0891b2;color:#fff}
.mol-q{display:flex;align-items:center;gap:5px;margin-top:7px}
.mol-q label{margin:0;white-space:nowrap;font-size:.68rem}
.mol-q input{width:65px;margin:0}
/* Toggle */
.toggle-row{display:flex;border:1.5px solid var(--border);border-radius:7px;overflow:hidden}
.toggle-opt{flex:1;padding:6px 10px;text-align:center;font-size:.75rem;font-weight:600;
  cursor:pointer;background:#fff;color:var(--text-sm);transition:.15s;border:none}
.toggle-opt.active{background:var(--accent);color:#fff}
/* Analysis */
.tool-grid{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
.tool-btn{font-size:.75rem;font-weight:600;padding:6px 13px;border-radius:7px;
  border:1.5px solid var(--border);cursor:pointer;background:#fff;color:var(--text-sm);transition:.15s}
.tool-btn.active{border-color:var(--accent);background:var(--accent);color:#fff}
.tool-btn.done{border-color:var(--green);background:var(--green-lt);color:var(--green)}
.tool-btn.done.active{background:var(--green);color:#fff}
/* Graph grid */
.graph-grid{display:grid;grid-template-columns:1fr;gap:22px;margin-top:14px;margin-left:-20px;margin-right:-20px}
.graph-grid.single{grid-template-columns:1fr}
.graph-card{background:#fff;border:1.5px solid var(--border);border-left:none;border-right:none;border-radius:0;padding:20px 24px;grid-column:1/-1}
.graph-card h4{font-size:.84rem;font-weight:700;color:var(--accent);margin-bottom:14px}
@media(max-width:700px){.graph-grid{grid-template-columns:1fr}}
/* Chip */
.chip{font-family:var(--mono);font-size:.71rem;padding:4px 11px;border-radius:20px;
  border:1.5px solid var(--border);background:var(--bg);color:var(--text-md);
  display:inline-flex;align-items:center;gap:5px}
.chip.ok{border-color:#86efb8;background:var(--green-lt);color:var(--green);font-weight:600}
.chip.fail{border-color:#fca5a5;background:var(--red-lt);color:var(--red)}
/* GPU info */
.gpu-info{font-family:var(--mono);font-size:.71rem;color:var(--green);
  background:var(--green-lt);border:1px solid #86efb8;border-radius:6px;
  padding:5px 10px;margin-top:6px;display:none}
/* Debug panel */
.dbg-panel{margin-top:10px;border:1.5px solid #fde68a;background:#fffbeb;
  border-radius:9px;padding:12px 14px;display:none}
.dbg-panel.open{display:block}
.dbg-section{margin-bottom:10px}
.dbg-section:last-child{margin-bottom:0}
.dbg-label{font-size:.67rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;
  color:#92400e;margin-bottom:4px}
.dbg-groups{display:flex;flex-wrap:wrap;gap:5px;margin-top:4px}
.dbg-grp-chip{font-family:var(--mono);font-size:.68rem;padding:2px 8px;border-radius:12px;
  border:1.5px solid var(--border);background:#fff;color:var(--text-md);cursor:pointer;
  transition:.15s}
.dbg-grp-chip:hover{border-color:var(--accent);color:var(--accent)}
.dbg-grp-chip.match{border-color:var(--green);background:var(--green-lt);color:var(--green);font-weight:700}
.dbg-grp-chip.near{border-color:var(--amber);background:var(--amber-lt);color:#92400e}
.dbg-cmd{font-family:var(--mono);font-size:.7rem;background:#fff;border:1px solid var(--border);
  border-radius:6px;padding:7px 10px;white-space:pre-wrap;word-break:break-all;color:var(--text-md)}
.dbg-console{font-family:var(--mono);font-size:.68rem;background:#1e1b2e;color:#c4b5fd;
  border-radius:7px;padding:8px 10px;max-height:200px;overflow-y:auto;white-space:pre-wrap;
  word-break:break-all;margin-top:4px}
.dbg-console .dbg-ok{color:#6ee7b7}
.dbg-console .dbg-err{color:#fca5a5}
.dbg-console .dbg-warn{color:#fde68a}
.dbg-result{padding:6px 10px;border-radius:6px;font-size:.74rem;font-weight:600;margin-top:6px}
.dbg-result.ok{background:var(--green-lt);color:var(--green);border:1px solid #6ee7b7}
.dbg-result.fail{background:var(--red-lt);color:var(--red);border:1px solid #fca5a5}
/* Edit-command modal */
.cmd-modal-bg{position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:999;
  display:flex;align-items:center;justify-content:center}
.cmd-modal{background:#fff;border-radius:14px;padding:22px 26px;width:min(660px,95vw);
  box-shadow:0 8px 40px rgba(0,0,0,.22);display:flex;flex-direction:column;gap:12px}
.cmd-modal h3{font-size:.95rem;font-weight:700;color:var(--text-hd);margin:0}
.cmd-modal label{font-size:.72rem;font-weight:600;color:var(--text-sm);
  display:block;margin-bottom:4px}
.cmd-modal textarea,.cmd-modal input[type=text]{
  width:100%;box-sizing:border-box;font-family:var(--mono);font-size:.73rem;
  border:1.5px solid var(--border);border-radius:7px;padding:8px 10px;
  resize:vertical;color:var(--text-md);background:var(--bg)}
.cmd-modal textarea{min-height:72px}
.cmd-modal .note{font-size:.68rem;color:var(--text-xs);
  background:#fefce8;border:1px solid #fde68a;border-radius:6px;padding:6px 10px}
.cmd-modal .row{display:flex;gap:8px;justify-content:flex-end;align-items:center}
.cmd-modal .reset-lnk{font-size:.72rem;color:var(--accent);cursor:pointer;
  text-decoration:underline;margin-right:auto}
.cmd-modified-dot{width:7px;height:7px;border-radius:50%;background:var(--amber);
  display:inline-block;margin-left:5px;vertical-align:middle;
  box-shadow:0 0 0 2px var(--amber-lt)}
.cuda-badge{display:inline-block;background:var(--accent-lt);color:var(--accent);
  border:1px solid #c4b5fd;border-radius:5px;padding:2px 8px;
  font-family:var(--mono);font-size:.68rem;margin-left:8px}
@keyframes spin{to{transform:rotate(360deg)}}
.spin{width:13px;height:13px;border:2.5px solid rgba(255,255,255,.35);
  border-top-color:#fff;border-radius:50%;animation:spin .65s linear infinite;display:inline-block}
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border-md);border-radius:3px}
.time-tag{font-size:.68rem;color:var(--text-xs);margin-top:3px}
/* ── Accordion / collapsible cards ── */
.acc-hdr{display:flex;align-items:center;justify-content:space-between;
  cursor:pointer;user-select:none;padding:2px 0}
.acc-hdr:hover .acc-arrow{color:var(--accent)}
.acc-arrow{font-size:.8rem;color:var(--text-xs);transition:.2s;margin-left:8px}
.acc-body{overflow:hidden;transition:max-height .25s ease,opacity .2s;
  max-height:2000px;opacity:1}
.acc-body.collapsed{max-height:0;opacity:0}
/* ── GMX version badge in tabbar ── */
.gmx-ver{margin-left:auto;font-family:var(--mono);font-size:.62rem;
  background:#ecfdf5;color:var(--green);border:1px solid #6ee7b7;
  border-radius:20px;padding:3px 10px;white-space:nowrap}
/* ── Sim folder list ── */
.sim-list{display:flex;flex-direction:column;gap:6px;margin-top:8px}
.sim-row{display:flex;align-items:center;gap:10px;padding:8px 12px;
  background:var(--bg);border:1.5px solid var(--border);border-radius:8px}
.sim-row.has-pdb{border-color:#a7f3d0}
.sim-row.no-pdb{border-color:#fca5a5;opacity:.65}
.sim-row input[type=checkbox]{width:16px;height:16px;accent-color:var(--accent);flex-shrink:0}
.sim-name{font-family:var(--mono);font-size:.78rem;font-weight:600;flex:1;min-width:0;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sim-pdb-tag{font-size:.68rem;color:var(--green);background:var(--green-lt);
  border:1px solid #6ee7b7;border-radius:12px;padding:2px 8px;white-space:nowrap}
.sim-no-pdb{font-size:.68rem;color:var(--red);background:var(--red-lt);
  border:1px solid #fca5a5;border-radius:12px;padding:2px 8px;white-space:nowrap}
.multi-progress{margin-top:10px;display:flex;flex-direction:column;gap:4px}
.multi-prog-row{display:flex;align-items:center;gap:8px;font-size:.74rem}
.multi-prog-bar{flex:1;height:6px;background:var(--border);border-radius:3px;overflow:hidden}
.multi-prog-fill{height:100%;background:var(--green);border-radius:3px;transition:.3s}
/* ── Auto Analysis ── */
.aa-check-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:8px;margin-top:10px}
.aa-check-card{display:flex;flex-direction:column;padding:9px 12px;
  background:var(--bg);border:1.5px solid var(--border);border-radius:8px;
  cursor:default;transition:border-color .16s,background .16s;user-select:none}
.aa-check-card:hover{border-color:var(--accent);background:var(--accent-lt)}
.aa-check-card.checked{border-color:var(--accent);background:var(--accent-lt)}
.aa-card-header{display:flex;align-items:center;gap:9px;cursor:pointer}
.aa-card-header input[type=checkbox]{width:15px;height:15px;accent-color:var(--accent);
  flex-shrink:0;cursor:pointer}
.aa-check-label{font-size:.78rem;font-weight:600;color:var(--text-md)}
.aa-check-card.checked .aa-check-label{color:var(--accent)}
.aa-check-card.status-running{border-color:var(--amber);background:var(--amber-lt)}
.aa-check-card.status-done{border-color:var(--green);background:var(--green-lt)}
.aa-check-card.status-error{border-color:var(--red);background:var(--red-lt)}
.aa-status-icon{margin-left:auto;font-size:.88rem;flex-shrink:0}
.aa-tool-opts{margin-top:7px;padding-top:7px;border-top:1px solid var(--border)}
.aa-tool-opts .ol{font-size:.63rem;font-weight:700;color:var(--text-xs);display:block;
  margin-bottom:2px;text-transform:uppercase;letter-spacing:.04em}
.aa-tool-opts .og{display:flex;gap:6px;flex-wrap:wrap}
.aa-tool-opts .og>div{flex:1;min-width:72px}
.aa-tool-opts select,.aa-tool-opts input[type=number]{font-size:.72rem;padding:2px 5px;
  border-radius:4px;border:1px solid var(--border);background:var(--bg);
  width:100%;color:var(--text);font-family:var(--sans)}
.aa-progress-bar{height:6px;background:#e9e3f8;border-radius:3px;overflow:hidden;margin-top:8px}
.aa-progress-fill{height:100%;background:var(--accent);border-radius:3px;transition:width .35s}
.aa-progress-label{font-size:.72rem;color:var(--text-sm);margin-top:5px}
.aa-results-grid{display:grid;grid-template-columns:1fr;gap:18px;margin-top:14px}
@media(max-width:720px){.aa-results-grid{grid-template-columns:1fr}}
.aa-result-card{background:var(--card);border:1.5px solid var(--border);border-radius:12px;
  padding:18px 20px;box-shadow:var(--sh)}
.aa-result-card h4{font-size:.82rem;font-weight:700;color:var(--accent);margin-bottom:12px;
  display:flex;align-items:center;gap:6px}
.aa-result-card.error-card{border-color:#fca5a5;background:var(--red-lt)}
.aa-result-card.error-card h4{color:var(--red)}
.aa-error-msg{font-family:var(--mono);font-size:.7rem;color:var(--red);
  background:#fff;border:1px solid #fca5a5;border-radius:6px;padding:8px 10px;
  white-space:pre-wrap;word-break:break-all;max-height:120px;overflow-y:auto}
.aa-mini-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.aa-mini-chart{background:var(--bg);border:1px solid var(--border);
  border-radius:8px;padding:10px 12px}
.aa-mini-chart h5{font-size:.72rem;font-weight:700;color:var(--text-sm);margin-bottom:8px}
</style>
</head>
<body>
<div class="shell">

<header>
  <div class="logo">⚗</div>
  <div>
    <h1>GROMACS <span>MD Pipeline</span></h1>
    <div style="font-size:.71rem;color:var(--text-sm);margin-top:1px">AMBER FF · GAFF2 · Web UI v3</div>
  </div>
  <span class="badge">v3</span>
</header>

<div class="tabbar">
  <button class="tab active" onclick="switchTab('pipeline',this)">⚙ Pipeline</button>
  <button class="tab" onclick="switchTab('analysis',this)">📊 Analysis</button>
  <button class="tab" onclick="switchTab('prepremote',this)">📦 Prep Remote</button>
  <button class="tab" onclick="switchTab('runhere',this)">🖥 Run Here</button>
  <button class="tab" onclick="switchTab('autoanalysis',this)">⚡ Auto Analysis</button>
  <span class="gmx-ver" id="gmx-ver-badge">detecting GROMACS…</span>
</div>

<!-- ═══ PIPELINE ═══ -->
<div id="pane-pipeline" class="pane active">

<!-- Project Folder -->
<div class="card">
  <div class="card-title"><span class="dot"></span>Project Folder</div>
  <div class="fg">
    <div>
      <label>Project name (custom folder name)</label>
      <input type="text" id="proj-name" placeholder="e.g. protein_ligand_study" oninput="updateProjPath()"/>
    </div>
    <div>
      <label>Base directory</label>
      <div class="file-row">
        <input type="text" id="base-dir" value="." placeholder="/path/to/workspace" oninput="updateProjPath()"/>
        <button class="btn btn-ghost btn-sm" onclick="pickDir('base-dir')">Browse</button>
      </div>
    </div>
  </div>
  <div style="margin-top:8px">
    <label>Full project path — all files (inputs + outputs) saved here</label>
    <div style="font-family:var(--mono);font-size:.78rem;color:var(--accent);
      background:var(--accent-lt);border:1px solid #c4b5fd;border-radius:6px;padding:7px 10px"
      id="proj-display">—</div>
  </div>
</div>

<!-- Input PDB -->
<div class="card">
  <div class="card-title"><span class="dot"></span>Input Complex PDB</div>
  <div class="file-row">
    <input type="text" id="pdb-path" placeholder="/path/to/complex.pdb" oninput="updateProjPath()"/>
    <button class="btn btn-ghost btn-sm" onclick="pickFile('pdb-path','pdb')">Browse</button>
    <button class="btn btn-primary btn-sm" id="detect-btn" onclick="autoDetect()">⚡ Auto-detect</button>
  </div>
  <div id="detect-msg" style="font-size:.71rem;color:var(--text-sm);margin-top:5px"></div>
  <div id="mol-area" style="display:none;margin-top:10px">
    <div class="sec">Molecules — click to toggle include/exclude</div>
    <div class="mol-grid" id="mol-grid"></div>
  </div>
</div>

<!-- pH -->
<div class="card">
  <div class="card-title"><span class="dot"></span>pH &amp; Protonation</div>
  <div class="fg">
    <div><label>pH</label><input type="number" id="ph" value="7.4" step="0.1" min="0" max="14"/></div>
  </div>
</div>

<!-- FF & Solvent -->
<div class="card">
  <div class="card-title"><span class="dot"></span>Force Field &amp; Solvent</div>
  <div class="fg three">
    <div>
      <label>Force field</label>
      <select id="ff">
        <option value="amber19sb" selected>amber19sb</option>
        <option value="amber14sb">amber14sb</option>
        <option value="amber99sb-ildn">amber99sb-ildn</option>
        <option value="amber99sb">amber99sb</option>
        <option value="amber03">amber03</option>
        <option value="amber99">amber99</option>
        <option value="amber96">amber96</option>
        <option value="amber94">amber94</option>
        <option value="ambergs">ambergs</option>
        <option value="charmm36-feb2026_cgenff-5.0">charmm36-feb2026 + CGenFF 5.0</option>
      </select>
    </div>
    <div>
      <label>Water model</label>
      <select id="water">
        <option value="tip3p" selected>tip3p</option>
        <option value="spc">spc</option>
        <option value="spce">spce</option>
        <option value="tip4p">tip4p</option>
        <option value="opc">opc (no built-in box)</option>
        <option value="opc3">opc3 (no built-in box)</option>
      </select>
    </div>
    <div>
      <label>Box type</label>
      <select id="boxtype">
        <option value="dodecahedron" selected>dodecahedron</option>
        <option value="cubic">cubic</option>
        <option value="triclinic">triclinic</option>
      </select>
    </div>
    <div><label>Box distance (nm)</label><input type="number" id="boxdist" value="1.0" step="0.1"/></div>
    <div><label>Temperature (K)</label><input type="number" id="temp" value="300" step="1"/></div>
    <div><label>Pressure (bar)</label><input type="number" id="pres" value="1.0" step="0.1"/></div>
    <div><label>CGenFF MOL2 (CHARMM ligand only)</label><input type="text" id="cgenff-mol2" placeholder="/path/to/ligand.mol2"/></div>
    <div><label>CGenFF STR (CHARMM ligand only)</label><input type="text" id="cgenff-str" placeholder="/path/to/ligand.str"/></div>
  </div>
  <p style="font-size:.71rem;color:var(--text-sm);margin-top:8px">
    CHARMM ligand setup requires the same MOL2 submitted to ParamChem and the resulting CGenFF STR file.
  </p>
</div>

<!-- Steps -->
<div class="card">
  <div class="card-title"><span class="dot"></span>Simulation Steps</div>
  <div class="fg four">
    <div>
      <label>EM steps</label>
      <input type="number" id="em-steps" value="100000" oninput="showTime(this,'em-t')"/>
      <div class="time-tag" id="em-t"></div>
    </div>
    <div>
      <label>NVT steps</label>
      <input type="number" id="nvt-steps" value="100000" oninput="showTime(this,'nvt-t')"/>
      <div class="time-tag" id="nvt-t"></div>
    </div>
    <div>
      <label>NPT steps</label>
      <input type="number" id="npt-steps" value="100000" oninput="showTime(this,'npt-t')"/>
      <div class="time-tag" id="npt-t"></div>
    </div>
    <div>
      <label>Production MD steps</label>
      <input type="number" id="md-steps" value="2500000" oninput="showTime(this,'md-t')"/>
      <div class="time-tag" id="md-t"></div>
    </div>
  </div>
</div>

<!-- Compute -->
<div class="card">
  <div class="card-title"><span class="dot"></span>Compute Resources</div>
  <div class="fg three">
    <div>
      <label>CPU threads for mdrun (0 = auto)</label>
      <input type="number" id="cpu-threads" value="0" min="0" max="256" oninput="updatePreview()"/>
    </div>
    <div>
      <label>GPU</label>
      <div class="toggle-row" style="margin-top:4px">
        <button class="toggle-opt active" id="gpu-off-btn" onclick="setGpu(false)">CPU only</button>
        <button class="toggle-opt" id="gpu-on-btn" onclick="setGpu(true)">GPU</button>
      </div>
    </div>
    <div id="gpu-id-wrap" style="display:none">
      <label>GPU device ID</label>
      <input type="text" id="gpu-id" value="0" oninput="updatePreview()"/>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:8px;margin-top:9px">
    <button class="btn btn-ghost btn-sm" onclick="detectCudaFor('gpu-info-box')">⚡ Detect CUDA</button>
    <div id="gpu-info-box" class="gpu-info" style="flex:1;margin:0;display:none"></div>
  </div>
  <div style="margin-top:9px;font-family:var(--mono);font-size:.72rem;color:var(--text-sm);
    background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:7px 10px"
    id="mdrun-preview"></div>
</div>

<!-- Options -->
<div class="card">
  <div class="card-title"><span class="dot"></span>Run Options</div>
  <div class="fg">
    <div>
      <label>Number of simulation runs</label>
      <input type="number" id="n-runs" value="1" min="1" max="99"/>
    </div>
    <div>
      <label>PBC correction</label>
      <div class="toggle-row" style="margin-top:4px">
        <button class="toggle-opt active" id="pbc-yes" onclick="setPbc(true)">PBC corrected</button>
        <button class="toggle-opt" id="pbc-no" onclick="setPbc(false)">No PBC (raw xtc)</button>
      </div>
    </div>
  </div>
  <div style="margin-top:10px;display:flex;gap:20px;flex-wrap:wrap">
    <label style="display:flex;align-items:center;gap:7px;cursor:pointer;font-size:.81rem">
      <input type="checkbox" id="skip-md"> Topology only (skip MD)
    </label>
    <label style="display:flex;align-items:center;gap:7px;cursor:pointer;font-size:.81rem">
      <input type="checkbox" id="skip-prod"> Skip production MD
    </label>
    <label style="display:flex;align-items:center;gap:7px;cursor:pointer;font-size:.81rem">
      <input type="checkbox" id="remove-water" checked> Remove water from PDB
    </label>
  </div>
</div>

<!-- Error Ignoring Card -->
<div class="card error-handling-card">
  <div class="card-title" style="display:flex;justify-content:space-between;align-items:center;width:100%;margin-bottom:0">
    <span><span class="dot"></span>Error Handling / Ignore Warnings</span>
    <button class="btn btn-ghost btn-sm" style="padding:2px 8px;font-size:10px;font-family:var(--sans)" onclick="toggleErrorCard('pipe-err-grid', this)">Show</button>
  </div>
  <div id="pipe-err-grid" style="display:none;margin-top:10px"></div>
</div>

<!-- Edit Pipeline Commands card -->
<div class="card">
  <div class="card-title" style="display:flex;justify-content:space-between;align-items:center;width:100%;margin-bottom:0">
    <span><span class="dot"></span>Edit Pipeline Commands
      <span id="pipe-cmd-badge" style="display:none;background:var(--accent);color:#fff;
        font-size:.62rem;font-weight:700;border-radius:9px;padding:1px 7px;margin-left:6px"></span>
    </span>
    <div style="display:flex;gap:6px;align-items:center">
      <button class="btn btn-ghost btn-sm" style="padding:3px 10px;font-size:.72rem" title="Upload a previously downloaded commands JSON file" onclick="uploadPipeCmds()">⬆ Upload</button>
      <button class="btn btn-ghost btn-sm" style="padding:3px 10px;font-size:.72rem" title="Download all commands as JSON" onclick="downloadPipeCmds()">⬇ Download</button>
      <button class="btn btn-ghost btn-sm" style="padding:4px 12px;font-size:.75rem" onclick="openPipeEditCmds()">✏ Manage</button>
    </div>
  </div>
  <div style="font-size:.72rem;color:var(--text-xs);margin-top:6px">
    Override any step's command before running — editconf, grompp, mdrun, genion, PBC passes, and more.
  </div>
</div>

<!-- Run button -->
<div class="action-bar">
  <button class="btn btn-green" id="run-btn" onclick="runPipeline()">
    <span class="spin" id="run-spin" style="display:none"></span>▶ Run Pipeline
  </button>
  <button class="btn btn-danger btn-sm" id="stop-btn" onclick="stopJob()" style="display:none">■ Stop</button>
  <div id="run-status" style="font-size:.78rem;color:var(--text-sm)"></div>
</div>

<!-- Progress bar -->
<div id="prog-wrap" style="display:none;margin-top:10px">
  <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px">
    <div class="prog-label" id="prog-label">—</div>
    <div style="font-family:var(--mono);font-size:.7rem;color:var(--accent);font-weight:600"
         id="step-counter"></div>
  </div>
  <div class="prog-bar"><div class="prog-fill" id="prog-fill" style="width:0%"></div></div>
</div>

<!-- Timeline + Console -->
<div id="run-output" style="display:none;margin-top:14px">
  <div style="display:grid;grid-template-columns:200px 1fr;gap:14px">
    <div>
      <div class="sec">Steps</div>
      <div class="timeline" id="timeline"></div>
    </div>
    <div>
      <div class="sec">Live Log</div>
      <div class="console" id="run-console"></div>
    </div>
  </div>
  <div id="run-chips" style="margin-top:10px;display:flex;flex-wrap:wrap;gap:8px"></div>
</div>

<!-- Pipeline Edit Commands Modal -->
<div id="pipe-cmd-modal-bg" class="cmd-modal-bg" style="display:none"
     onclick="if(event.target===this)closePipeEditCmds()">
  <div class="cmd-modal" style="width:min(720px,96vw);max-height:88vh;display:flex;flex-direction:column">
    <h3>✏ Edit Pipeline Commands</h3>
    <p style="font-size:.72rem;color:var(--text-xs);margin:5px 0 12px">
      Override any step's shell command. Leave blank to use the auto-generated default.
      Use <code style="background:var(--bg);padding:1px 4px;border-radius:3px">\\n</code>
      in the stdin field to separate multiple input lines.
      Overrides are saved for this session only.
    </p>
    <div id="pipe-cmd-steps-list" style="overflow-y:auto;flex:1;padding-right:4px"></div>
    <div class="row" style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border);flex-wrap:wrap;gap:6px">
      <a class="reset-lnk" onclick="resetAllPipeCmds()">Reset all</a>
      <div style="flex:1"></div>
      <button class="btn btn-ghost btn-sm" title="Upload a previously downloaded commands JSON file"
              onclick="uploadPipeCmds()">⬆ Upload</button>
      <button class="btn btn-ghost btn-sm" title="Download all commands (overrides + auto-generated) as JSON"
              onclick="downloadPipeCmds()">⬇ Download</button>
      <button class="btn btn-ghost btn-sm" onclick="closePipeEditCmds()">Close</button>
      <button class="btn btn-primary btn-sm" onclick="savePipeCmds()">Save</button>
    </div>
  </div>
</div>

</div><!-- /pipeline -->

<!-- ═══ ANALYSIS ═══ -->
<div id="pane-analysis" class="pane">

<div class="card">
  <div class="card-title"><span class="dot"></span>Input Files</div>
  <div class="fg">
    <div>
      <label>Trajectory (.xtc/.trr)</label>
      <div class="file-row">
        <input type="text" id="an-traj" placeholder="outdir/md_noPBC_fit.xtc"/>
        <button class="btn btn-ghost btn-sm" onclick="pickFile('an-traj','traj')">Browse</button>
      </div>
    </div>
    <div>
      <label>TPR (.tpr)</label>
      <div class="file-row">
        <input type="text" id="an-tpr" placeholder="outdir/md.tpr"/>
        <button class="btn btn-ghost btn-sm" onclick="pickFile('an-tpr','tpr')">Browse</button>
      </div>
    </div>
    <div>
      <label>EDR (.edr) — Energy tools</label>
      <div class="file-row">
        <input type="text" id="an-edr" placeholder="outdir/md.edr"/>
        <button class="btn btn-ghost btn-sm" onclick="pickFile('an-edr','edr')">Browse</button>
      </div>
    </div>
    <div>
      <label>Output directory</label>
      <input type="text" id="an-outdir" value="analysis_output"/>
    </div>
  </div>
  <div style="margin-top:10px">
    <label>Trajectory mode</label>
    <div class="toggle-row" style="max-width:330px;margin-top:4px">
      <button class="toggle-opt active" id="an-pbc-yes" onclick="setAnPbc(true)">PBC corrected (fit.xtc)</button>
      <button class="toggle-opt" id="an-pbc-no" onclick="setAnPbc(false)">Raw (md.xtc)</button>
    </div>
  </div>
</div>

<div class="card">
  <div class="card-title"><span class="dot"></span>Analysis Tools</div>
  <div class="tool-grid">
    <button class="tool-btn active" id="tool-equil_all"  onclick="selTool('equil_all')">📊 Equilibration</button>
    <button class="tool-btn"        id="tool-sys_stab"   onclick="selTool('sys_stab')">📊 System Stability</button>
    <button class="tool-btn"        id="tool-rmsd"       onclick="selTool('rmsd')">RMSD</button>
    <button class="tool-btn"        id="tool-rmsf"       onclick="selTool('rmsf')">RMSF</button>
    <button class="tool-btn"        id="tool-rg"         onclick="selTool('rg')">Radius of Gyration</button>
    <button class="tool-btn"        id="tool-hbond"      onclick="selTool('hbond')">H-Bonds</button>
    <button class="tool-btn"        id="tool-sasa"       onclick="selTool('sasa')">SASA</button>
    <button class="tool-btn"        id="tool-energy"     onclick="selTool('energy')">Energy</button>
    <button class="tool-btn"        id="tool-dist"       onclick="selTool('dist')">Distance</button>
    <button class="tool-btn"        id="tool-pca"        onclick="selTool('pca')">PCA</button>
    <button class="tool-btn"        id="tool-fel"        onclick="selTool('fel')">🌄 FEL</button>
    <button class="tool-btn"        id="tool-dssp"       onclick="selTool('dssp')">🧬 DSSP</button>
    <button class="tool-btn"        id="tool-prolif"     onclick="selTool('prolif')">🔗 ProLIF Interactions</button>
    <button class="tool-btn"        id="tool-single_res" onclick="selTool('single_res')">🔍 Single Residue</button>
  </div>

  <!-- Tool option panels -->
  <div id="tp-rmsd" class="tp"><div class="fg"><div><label>Group</label>
    <select id="rmsd-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
  </div></div></div>
  <div id="tp-rmsf" class="tp" style="display:none">
    <div class="fg"><div><label>Group</label>
      <select id="rmsf-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
    </div></div>
    <div style="display:flex;align-items:center;gap:8px;margin-top:8px">
      <button class="btn btn-ghost btn-sm" onclick="runRmsfDebug()" id="dbg-rmsf-btn">🔍 Debug RMSF</button>
      <span id="dbg-rmsf-status" style="font-size:.72rem;color:var(--text-xs)"></span>
    </div>
    <div class="dbg-panel" id="dbg-rmsf-panel">
      <div class="dbg-section">
        <div class="dbg-label">📋 Available groups in TPR</div>
        <div class="dbg-groups" id="dbg-groups-list"><span style="font-size:.7rem;color:var(--text-xs)">Run debug to see groups</span></div>
        <div style="font-size:.67rem;color:var(--text-xs);margin-top:4px">
          🟢 exact match &nbsp; 🟡 close match &nbsp; click any chip to use it
        </div>
      </div>
      <div class="dbg-section">
        <div class="dbg-label">⌨ Command sent</div>
        <div class="dbg-cmd" id="dbg-cmd-shown">—</div>
        <div style="margin-top:4px"><span class="dbg-label">stdin: </span>
          <code id="dbg-stdin-shown" style="font-size:.69rem;background:#fff;padding:1px 6px;border-radius:4px;border:1px solid var(--border)">—</code>
        </div>
      </div>
      <div class="dbg-section">
        <div class="dbg-label">📤 GROMACS full output</div>
        <div class="dbg-console" id="dbg-gmx-out">—</div>
      </div>
      <div id="dbg-result-box"></div>
    </div>
  </div>
  <div id="tp-rg" class="tp" style="display:none"><div class="fg"><div><label>Group</label>
    <select id="rg-grp"><option>Protein</option><option>Backbone</option></select>
  </div></div></div>
  <div id="tp-hbond" class="tp" style="display:none"><div class="fg">
    <div><label>Donor group</label>
      <select id="hb-g1"><option>Protein</option><option>Backbone</option><option>System</option></select></div>
    <div><label>Acceptor group</label>
      <select id="hb-g2"><option>Protein</option><option>Water</option><option>System</option></select></div>
  </div></div>
  <div id="tp-sasa" class="tp" style="display:none"><div class="fg"><div><label>Group</label>
    <select id="sasa-grp"><option>Protein</option><option>System</option></select>
  </div></div></div>
  <div id="tp-energy" class="tp" style="display:none"><div class="fg"><div><label>Energy term</label>
    <select id="en-term">
      <option>Potential</option><option>Kinetic-En.</option>
      <option>Total-Energy</option><option>Temperature</option><option>Pressure</option>
    </select>
  </div></div></div>
  <div id="tp-dist" class="tp" style="display:none"><div class="fg">
    <div><label>Group 1</label>
      <select id="dist-g1"><option>Backbone</option><option>Protein</option></select></div>
    <div><label>Group 2</label>
      <select id="dist-g2"><option>non-Water</option><option>System</option></select></div>
  </div></div>
  <div id="tp-pca" class="tp" style="display:none"><div class="fg">
    <div><label>Group</label>
      <select id="pca-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
    </div>
    <div><label>Clusters (k)</label>
      <select id="pca-k"><option value="2">2</option><option value="3" selected>3</option><option value="4">4</option><option value="5">5</option></select>
    </div>
  </div>
  <p style="font-size:.72rem;color:var(--text-sm);margin-top:6px">PC1 vs PC2 scatter coloured by KMeans — distinct conformational states.</p>
  </div>
  <div id="tp-fel" class="tp" style="display:none"><div class="fg">
    <div><label>Group</label>
      <select id="fel-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
    </div>
    <div><label>Target PC1</label>
      <input id="fel-pc1" type="number" step="0.01" placeholder="auto" style="width:80px">
    </div>
    <div><label>Target PC2</label>
      <input id="fel-pc2" type="number" step="0.01" placeholder="auto" style="width:80px">
    </div>
  </div>
  <p style="font-size:.72rem;color:var(--text-sm);margin-top:6px">Free Energy Landscape via KDE · marks global minimum and closest trajectory frame.</p>
  </div>
  <div id="tp-equil_all" class="tp" style="display:none">
    <p style="font-size:.74rem;color:var(--text-sm);margin-bottom:6px">
      Runs all 4 equilibration parameters: Potential, Temperature, Pressure and Density. Uses EDR file set above.</p>
  </div>

  <!-- System Stability -->
  <div id="tp-sys_stab" class="tp" style="display:none">
    <p style="font-size:.74rem;color:var(--text-sm);margin-bottom:6px">
      Runs Temperature, Pressure, Density and Total Energy from production MD EDR. Uses EDR file set above.</p>
  </div>

  <!-- DSSP -->
  <div id="tp-dssp" class="tp" style="display:none">
    <p style="font-size:.74rem;color:var(--text-sm);margin-bottom:6px">
      Secondary structure content over time (Helix, Sheet, Turn, Coil) as % of total residues.
      Requires GROMACS 2023+ with <code>gmx dssp</code>.</p>
  </div>

  <!-- ProLIF -->
  <div id="tp-prolif" class="tp" style="display:none">
    <div style="background:#fff0f6;border:1px solid #f9a8d4;border-radius:7px;padding:8px 11px;font-size:.71rem;color:#9d174d;margin-bottom:8px">
      Requires: <code>pip install prolif MDAnalysis</code>
    </div>
    <div class="fg">
      <div><label>Ligand resname</label>
        <input type="text" id="plf-lig" placeholder="e.g. LIG" style="font-family:var(--mono);font-size:.8rem;width:90px"/></div>
      <div><label>Ligand resid (fallback)</label>
        <input type="text" id="plf-resid" placeholder="e.g. 1" style="font-family:var(--mono);font-size:.8rem;width:70px"/></div>
    </div>
    <div class="fg" style="margin-top:6px">
      <div><label>Occupancy cutoff (%)</label>
        <input type="number" id="plf-cutoff" value="30" min="0" max="100" style="width:70px"/></div>
      <div><label>Every N frames</label>
        <input type="number" id="plf-step" value="2" min="1" style="width:60px"/></div>
      <div><label>Protein radius (Å)</label>
        <input type="number" id="plf-radius" value="20" min="1" style="width:70px"/></div>
    </div>
  </div>

  <!-- Single Residue Interactions -->
  <div id="tp-single_res" class="tp" style="display:none">
    <div style="background:#eff6ff;border:1px solid #93c5fd;border-radius:7px;padding:8px 11px;font-size:.71rem;color:#1e40af;margin-bottom:8px">
      Uses a PDB file (not trajectory). Requires: <code>pip install MDAnalysis</code>
    </div>
    <div class="fg">
      <div><label>PDB file path</label>
        <div class="file-row"><input type="text" id="sr-pdb" placeholder="complex.pdb" style="font-family:var(--mono);font-size:.78rem;min-width:180px"/>
        <button class="btn btn-ghost btn-sm" onclick="pickFile('sr-pdb','pdb')">Browse</button></div></div>
      <div><label>Target residue ID</label>
        <input type="number" id="sr-resid" value="198" style="width:80px"/></div>
      <div><label>Cutoff (Å)</label>
        <input type="number" id="sr-cutoff" value="5.0" step="0.5" style="width:70px"/></div>
    </div>
  </div>

  <!-- Edit-command modal (hidden by default) -->
  <div id="cmd-modal-bg" class="cmd-modal-bg" style="display:none" onclick="if(event.target===this)closeEditCmd()">
    <div class="cmd-modal">
      <h3>✏ Edit Command — <span id="cmd-modal-title"></span></h3>
      <div class="note">Changes apply only for this session. Restarting the server always resets to defaults.</div>
      <div>
        <label>Command</label>
        <textarea id="cmd-edit-cmd" rows="3" spellcheck="false"></textarea>
      </div>
      <div>
        <label>Stdin — group selection</label>
        <select id="cmd-edit-stdin-sel"
          style="width:100%;margin-top:3px;font-family:var(--mono);font-size:.8rem;
                 padding:5px 8px;border:1px solid var(--border);border-radius:6px;background:var(--bg)">
        </select>
        <div style="font-size:.67rem;color:var(--text-xs);margin-top:3px">
          Select the group(s) passed to GROMACS via stdin. Each option encodes the full stdin string
          (use <code>\\n</code> between selections where two groups are needed).
        </div>
      </div>
      <div id="cmd-edit-hint" style="font-size:.68rem;color:var(--text-xs)"></div>
      <div class="row">
        <span class="reset-lnk" onclick="resetEditCmd()">↺ Reset to default</span>
        <button class="btn btn-ghost btn-sm" onclick="closeEditCmd()">Cancel</button>
        <button class="btn btn-primary btn-sm" onclick="saveEditCmd()">Save</button>
      </div>
    </div>
  </div>

  <div class="action-bar">
    <button class="btn btn-primary" id="an-run-btn" onclick="runAnalysis()">
      <span class="spin" id="an-spin" style="display:none"></span>▶ Run Analysis
    </button>
    <button class="btn btn-ghost btn-sm" id="an-edit-btn" onclick="openEditCmd()" title="Edit the GMX command for the current tool">
      ✏ Edit Command<span id="cmd-modified-dot" class="cmd-modified-dot" style="display:none"></span>
    </button>
    <button class="btn btn-ghost btn-sm" id="an-prolif-run-btn" onclick="runProlif()" style="display:none">▶ Run ProLIF</button>
    <button class="btn btn-ghost btn-sm" id="an-sr-run-btn" onclick="runSingleRes()" style="display:none">▶ Run Single Residue</button>
    <button class="btn btn-danger btn-sm" id="an-stop-btn" onclick="stopAnalysis()" style="display:none">■ Stop</button>
    <div id="an-status" style="font-size:.78rem;color:var(--text-sm)"></div>
  </div>
  <div id="an-output" style="display:none;margin-top:10px">
    <div class="console" id="an-console" style="min-height:60px;max-height:130px"></div>
  </div>
</div>

<div id="graphs-area" style="display:none">
  <div class="sec" id="graphs-title">Results</div>
  <div class="graph-grid" id="graph-grid"></div>
  <div style="margin-top:10px">
    <button class="btn btn-dl btn-sm" id="dl-btn" style="display:none" onclick="dlXvg()">⬇ Download XVG</button>
    <span id="dl-path" style="font-family:var(--mono);font-size:.7rem;color:var(--text-xs);margin-left:10px"></span>
  </div>
</div>

</div><!-- /analysis -->

<!-- ═══ RUN HERE ═══ -->
<div id="pane-runhere" class="pane">

<div class="card">
  <div class="card-title"><span class="dot"></span>Prepped Folders</div>
  <p style="font-size:.74rem;color:var(--text-sm);margin-bottom:10px">
    Point to a folder whose <b>subfolders</b> were prepared by the <em>Prep Remote</em> tab
    (each must contain <code>ionized.gro</code> + <code>topol.top</code> + MDP files).
    Run Here will execute <b>EM → NVT → NPT → Production MD → PBC correction</b> on each.
  </p>
  <div class="fg">
    <div>
      <label>Prepped simulations folder</label>
      <div class="file-row">
        <input type="text" id="rh-main" placeholder="/path/to/prep_output_folder" oninput="rhUpdatePaths()"/>
        <button class="btn btn-ghost btn-sm" onclick="pickDir('rh-main').then(rhUpdatePaths)">Browse</button>
      </div>
    </div>
    <div>
      <label>Output subfolder (leave blank to write into each sim folder)</label>
      <div class="file-row">
        <input type="text" id="rh-output-sub" placeholder="md_outputs" oninput="rhUpdatePaths()"/>
        <button class="btn btn-ghost btn-sm" onclick="pickDirInto('rh-output-sub')">Browse</button>
      </div>
    </div>
    <div class="span2">
      <label>Resolved paths preview</label>
      <div style="font-family:var(--mono);font-size:.71rem;color:var(--accent);
        background:var(--accent-lt);border:1px solid #c4b5fd;border-radius:6px;
        padding:7px 10px;line-height:1.8" id="rh-paths-preview">—</div>
    </div>
  </div>
  <div style="margin-top:10px;display:flex;gap:8px;align-items:center">
    <button class="btn btn-primary btn-sm" onclick="rhScanFolders()">🔍 Scan for Prepped Folders</button>
    <div id="rh-scan-msg" style="font-size:.74rem;color:var(--text-sm)"></div>
  </div>
</div>

<div class="card" id="rh-sims-card" style="display:none">
  <div class="card-title"><span class="dot"></span>Prepped Folders Found</div>
  <div style="display:flex;gap:8px;margin-bottom:8px">
    <button class="btn btn-ghost btn-sm" onclick="rhSelectAll(true)">Select All</button>
    <button class="btn btn-ghost btn-sm" onclick="rhSelectAll(false)">Deselect All</button>
    <span id="rh-sel-count" style="font-size:.74rem;color:var(--text-sm);margin-left:4px"></span>
  </div>
  <div class="sim-list" id="rh-sim-list"></div>
</div>

<div class="card" id="rh-settings-card" style="display:none">
  <div class="card-title"><span class="dot"></span>Simulation Settings</div>
  <p style="font-size:.74rem;color:var(--text-sm);margin-bottom:10px">
    Step counts override the values in the MDP files from the prepped folder.
  </p>
  <div class="fg three">
    <div><label>Temperature (K)</label><input type="number" id="rh-temp" value="300" step="1"/></div>
    <div><label>EM steps</label><input type="number" id="rh-em-steps" value="100000"/></div>
    <div><label>NVT steps</label><input type="number" id="rh-nvt-steps" value="100000"/></div>
    <div><label>NPT steps</label><input type="number" id="rh-npt-steps" value="100000"/></div>
    <div><label>Production steps</label><input type="number" id="rh-md-steps" value="2500000"/></div>
    <div>
      <label>PBC correction</label>
      <div class="toggle-row" style="margin-top:4px">
        <button class="toggle-opt active" id="rh-pbc-yes" onclick="rhSetPbc(true)">PBC corrected</button>
        <button class="toggle-opt" id="rh-pbc-no" onclick="rhSetPbc(false)">Raw xtc</button>
      </div>
    </div>
  </div>
  <div class="sec" style="margin-top:12px">Hardware</div>
  <div style="display:flex;align-items:center;gap:14px;margin-top:6px;flex-wrap:wrap">
    <div style="display:flex;align-items:center;gap:8px">
      <label style="margin:0;font-size:.75rem;color:var(--text-sm)">mdrun on:</label>
      <div class="toggle-row" style="width:180px">
        <button class="toggle-opt active" id="rh-cpu-btn" onclick="rhSetGpu(false)">CPU</button>
        <button class="toggle-opt" id="rh-gpu-btn" onclick="rhSetGpu(true)">GPU</button>
      </div>
    </div>
    <div id="rh-gpu-id-wrap" style="display:none;align-items:center;gap:6px">
      <label style="margin:0;font-size:.75rem;color:var(--text-sm)">GPU ID:</label>
      <input type="text" id="rh-gpu-id" value="0" style="width:50px"/>
    </div>
    <button class="btn btn-ghost btn-sm" onclick="rhDetectCuda()">⚡ Detect CUDA</button>
    <div id="rh-cuda-info" class="gpu-info" style="flex:1;margin:0;display:none"></div>
  </div>
</div>

<!-- Error Ignoring Card -->
<div class="card error-handling-card">
  <div class="card-title" style="display:flex;justify-content:space-between;align-items:center;width:100%;margin-bottom:0">
    <span><span class="dot"></span>Error Handling / Ignore Warnings</span>
    <button class="btn btn-ghost btn-sm" style="padding:2px 8px;font-size:10px;font-family:var(--sans)" onclick="toggleErrorCard('rh-err-grid', this)">Show</button>
  </div>
  <div id="rh-err-grid" style="display:none;margin-top:10px"></div>
</div>

<div class="action-bar" id="rh-action-bar" style="display:none">
  <button class="btn btn-green" id="rh-run-btn" onclick="rhRun()">
    <span class="spin" id="rh-spin" style="display:none"></span>▶ Run Selected Simulations
  </button>
  <button class="btn btn-danger btn-sm" id="rh-stop-btn" onclick="rhStop()" style="display:none">■ Stop</button>
  <div id="rh-run-status" style="font-size:.78rem;color:var(--text-sm)"></div>
</div>

<div id="rh-output" style="display:none;margin-top:14px">
  <div class="sec">Live Log</div>
  <div class="console" id="rh-console"></div>
</div>

</div><!-- /runhere -->

<!-- ═══ PREP REMOTE ═══ -->
<div id="pane-prepremote" class="pane">

<div class="card">
  <div class="card-title"><span class="dot"></span>Folder Structure</div>
  <p style="font-size:.74rem;color:var(--text-sm);margin-bottom:10px">
    Select a main folder. Subfolders containing PDB files will be detected automatically.
    For each simulation, all topology files + energy minimisation will be prepared.
    The output can be copied to another system to run NVT → NPT → Production MD there.
  </p>
  <div class="fg">
    <div>
      <label>Main Folder</label>
      <div class="file-row">
        <input type="text" id="pr-main" placeholder="/path/to/main_folder" oninput="prUpdatePaths()"/>
        <button class="btn btn-ghost btn-sm" onclick="pickDirInto('pr-main').then(prUpdatePaths)">Browse</button>
      </div>
    </div>
    <div>
      <label>Input Subfolder (contains individual docking/sim folders)</label>
      <div class="file-row">
        <input type="text" id="pr-input-sub" placeholder="docking_results" oninput="prUpdatePaths()"/>
        <button class="btn btn-ghost btn-sm" onclick="pickDirInto('pr-input-sub')">Browse</button>
      </div>
    </div>
    <div>
      <label>Prep Output Subfolder (prepared files go here)</label>
      <input type="text" id="pr-output-sub" value="prep_files" oninput="prUpdatePaths()"/>
    </div>
    <div>
      <label>Paths preview</label>
      <div style="font-family:var(--mono);font-size:.71rem;color:var(--accent);
        background:var(--accent-lt);border:1px solid #c4b5fd;border-radius:6px;
        padding:7px 10px;line-height:1.8" id="pr-paths-preview">—</div>
    </div>
  </div>
  <div style="margin-top:10px;display:flex;gap:8px;align-items:center">
    <button class="btn btn-primary btn-sm" onclick="prScanFolders()">🔍 Scan for Sim Folders</button>
    <div id="pr-scan-msg" style="font-size:.74rem;color:var(--text-sm)"></div>
  </div>
</div>

<div class="card" id="pr-sims-card" style="display:none">
  <div class="card-title"><span class="dot"></span>Simulation Folders Found</div>
  <div style="display:flex;gap:8px;margin-bottom:8px">
    <button class="btn btn-ghost btn-sm" onclick="prSelectAll(true)">Select All</button>
    <button class="btn btn-ghost btn-sm" onclick="prSelectAll(false)">Deselect All</button>
    <span id="pr-sel-count" style="font-size:.74rem;color:var(--text-sm);margin-left:4px"></span>
  </div>
  <div class="sim-list" id="pr-sim-list"></div>
</div>

<div class="card" id="pr-settings-card" style="display:none">
  <div class="card-title"><span class="dot"></span>Prep Settings</div>
  <p style="font-size:.74rem;color:var(--text-sm);margin-bottom:10px">
    Runs all 10 topology + EM steps locally (CPU or GPU). Output folder contains
    <b>em.gro</b> + full topology and MDP files — ready to transfer to a remote system
    for NVT → NPT → Production MD.
  </p>
  <div class="fg three">
    <div><label>Force field</label>
      <select id="pr-ff">
        <option value="amber19sb" selected>amber19sb</option>
        <option value="amber14sb">amber14sb</option>
        <option value="amber99sb-ildn">amber99sb-ildn</option>
        <option value="amber99sb">amber99sb</option>
        <option value="amber03">amber03</option>
        <option value="charmm36-feb2026_cgenff-5.0">charmm36-feb2026 + CGenFF 5.0</option>
      </select>
    </div>
    <div><label>Water model</label>
      <select id="pr-water">
        <option value="tip3p" selected>tip3p</option>
        <option value="spc">spc</option>
        <option value="spce">spce</option>
        <option value="tip4p">tip4p</option>
      </select>
    </div>
    <div><label>pH</label><input type="number" id="pr-ph" value="7.4" step="0.1" min="0" max="14"/></div>
    <div><label>Temperature (K)</label><input type="number" id="pr-temp" value="300" step="1"/></div>
    <div><label>EM steps</label><input type="number" id="pr-em-steps" value="100000"/></div>
    <div><label>NVT steps (MDP only, not run)</label><input type="number" id="pr-nvt-steps" value="100000"/></div>
    <div><label>NPT steps (MDP only, not run)</label><input type="number" id="pr-npt-steps" value="100000"/></div>
    <div><label>Production steps (MDP only, not run)</label><input type="number" id="pr-md-steps" value="2500000"/></div>
    <div><label>Ligand residue name <span style="font-weight:400;color:var(--text-sm)">(auto-detect if blank)</span></label><input type="text" id="pr-ligand" placeholder="e.g. LIG" style="text-transform:uppercase"/></div>
    <div><label>Ligand net charge</label><input type="number" id="pr-nc-lig" value="0" step="1"/></div>
    <div><label>CGenFF MOL2 (CHARMM ligand only)</label><input type="text" id="pr-cgenff-mol2" placeholder="/path/to/ligand.mol2"/></div>
    <div><label>CGenFF STR (CHARMM ligand only)</label><input type="text" id="pr-cgenff-str" placeholder="/path/to/ligand.str"/></div>
  </div>
  <div class="sec" style="margin-top:12px">EM Hardware</div>
  <div style="display:flex;align-items:center;gap:12px;margin-top:6px;flex-wrap:wrap">
    <label style="margin:0;font-size:.75rem;color:var(--text-sm)">Run EM on:</label>
    <div class="toggle-row" style="width:200px">
      <button class="toggle-opt active" id="pr-cpu-btn" onclick="prSetGpu(false)">CPU</button>
      <button class="toggle-opt" id="pr-gpu-btn" onclick="prSetGpu(true)">GPU</button>
    </div>
    <button class="btn btn-ghost btn-sm" onclick="detectCudaFor('pr-gpu-info')">⚡ Detect CUDA</button>
    <div id="pr-gpu-info" class="gpu-info" style="margin:0;display:none"></div>
  </div>
</div>

<!-- Error Ignoring Card -->
<div class="card error-handling-card">
  <div class="card-title" style="display:flex;justify-content:space-between;align-items:center;width:100%;margin-bottom:0">
    <span><span class="dot"></span>Error Handling / Ignore Warnings</span>
    <button class="btn btn-ghost btn-sm" style="padding:2px 8px;font-size:10px;font-family:var(--sans)" onclick="toggleErrorCard('pr-err-grid', this)">Show</button>
  </div>
  <div id="pr-err-grid" style="display:none;margin-top:10px"></div>
</div>

<div class="action-bar" id="pr-action-bar" style="display:none">
  <button class="btn btn-green" id="pr-run-btn" onclick="prRun()">
    <span class="spin" id="pr-spin" style="display:none"></span>📦 Prepare Files for Remote
  </button>
  <button class="btn btn-danger btn-sm" id="pr-stop-btn" onclick="prStop()" style="display:none">■ Stop</button>
  <div id="pr-run-status" style="font-size:.78rem;color:var(--text-sm)"></div>
</div>

<div id="pr-output" style="display:none;margin-top:14px">
  <div class="sec">Live Log</div>
  <div class="console" id="pr-console"></div>
  <div id="pr-result-box" style="display:none;margin-top:10px;padding:12px;
    background:var(--green-lt);border:1.5px solid #6ee7b7;border-radius:10px;
    font-size:.8rem;color:var(--green)">
    <b>✓ Prep complete.</b> Transfer the output folder to your remote system.
    Energy minimisation is done — start from NVT:<br/>
    <code style="background:#fff;padding:2px 6px;border-radius:4px;
    font-family:var(--mono)">gmx grompp -f nvt.mdp -c em.gro -r em.gro -p topol.top -o nvt.tpr &amp;&amp; gmx mdrun -deffnm nvt</code>
  </div>
</div>

</div><!-- /prepremote -->

<!-- ═══ AUTO ANALYSIS ═══ -->
<div id="pane-autoanalysis" class="pane">

<div class="card">
  <div class="card-title"><span class="dot"></span>Input Files</div>
  <div class="fg">
    <div>
      <label>Trajectory (.xtc/.trr)</label>
      <div class="file-row">
        <input type="text" id="aa-traj" placeholder="outdir/md_noPBC_fit.xtc" oninput="sessionStorage.setItem('aa_aa-traj',this.value)"/>
        <button class="btn btn-ghost btn-sm" onclick="pickFile('aa-traj','traj')">Browse</button>
      </div>
    </div>
    <div>
      <label>TPR (.tpr)</label>
      <div class="file-row">
        <input type="text" id="aa-tpr" placeholder="outdir/md.tpr" oninput="sessionStorage.setItem('aa_aa-tpr',this.value)"/>
        <button class="btn btn-ghost btn-sm" onclick="pickFile('aa-tpr','tpr')">Browse</button>
      </div>
    </div>
    <div>
      <label>EDR (.edr)</label>
      <div class="file-row">
        <input type="text" id="aa-edr" placeholder="outdir/md.edr" oninput="sessionStorage.setItem('aa_aa-edr',this.value)"/>
        <button class="btn btn-ghost btn-sm" onclick="pickFile('aa-edr','edr')">Browse</button>
      </div>
    </div>
    <div>
      <label>Output Directory</label>
      <input type="text" id="aa-outdir" value="analysis_output" oninput="sessionStorage.setItem('aa_aa-outdir',this.value)"/>
    </div>
    <div>
      <label>Ligand / Env group <span style="font-size:.65rem;color:var(--text-xs)">(auto-detect below)</span></label>
      <select id="aa-grp2">
        <option value="non-Water">non-Water</option>
      </select>
    </div>
  </div>
  <div class="action-bar" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--border)">
    <button class="btn btn-ghost btn-sm" onclick="aaDetectLigand()">🔍 Detect Ligand</button>
    <span id="aa-ligand-status" style="font-size:.72rem;color:var(--text-xs)"></span>
    <button class="btn btn-ghost btn-sm" onclick="aaCopyFromAnalysis()"
      style="margin-left:4px">↙ Copy from Analysis</button>
    <span id="aa-copy-status" style="font-size:.72rem;color:var(--green);margin-left:6px"></span>
  </div>
</div>

<div class="card">
  <div class="card-title"><span class="dot"></span>Select Analyses</div>
  <div style="display:flex;gap:8px;margin-bottom:8px">
    <button class="btn btn-ghost btn-sm" onclick="aaSelectAll()">✓ Select All</button>
    <button class="btn btn-ghost btn-sm" onclick="aaDeselectAll()">✗ Deselect All</button>
  </div>
  <div class="aa-check-grid" id="aa-check-grid">

    <!-- Equilibration — no per-tool options -->
    <div class="aa-check-card" data-tid="equil_all">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">Equilibration Overview (4-panel)</span>
        <span class="aa-status-icon" id="aa-si-equil_all"></span>
      </label>
    </div>

    <!-- System Stability — no per-tool options -->
    <div class="aa-check-card" data-tid="sys_stab">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">System Stability (4-panel)</span>
        <span class="aa-status-icon" id="aa-si-sys_stab"></span>
      </label>
    </div>

    <!-- RMSD -->
    <div class="aa-check-card" data-tid="rmsd">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">RMSD</span>
        <span class="aa-status-icon" id="aa-si-rmsd"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og"><div>
          <span class="ol">Group</span>
          <select id="aa-rmsd-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
        </div></div>
      </div>
    </div>

    <!-- RMSF -->
    <div class="aa-check-card" data-tid="rmsf">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">RMSF</span>
        <span class="aa-status-icon" id="aa-si-rmsf"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og"><div>
          <span class="ol">Group</span>
          <select id="aa-rmsf-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
        </div></div>
      </div>
    </div>

    <!-- Radius of Gyration -->
    <div class="aa-check-card" data-tid="rg">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">Radius of Gyration</span>
        <span class="aa-status-icon" id="aa-si-rg"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og"><div>
          <span class="ol">Group</span>
          <select id="aa-rg-grp"><option>Protein</option><option>Backbone</option></select>
        </div></div>
      </div>
    </div>

    <!-- H-Bonds -->
    <div class="aa-check-card" data-tid="hbond">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">H-Bonds</span>
        <span class="aa-status-icon" id="aa-si-hbond"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og">
          <div><span class="ol">Donor</span>
            <select id="aa-hb-g1"><option>Protein</option><option>Backbone</option><option>System</option></select>
          </div>
          <div><span class="ol">Acceptor</span>
            <select id="aa-hb-g2"><option>Protein</option><option>Water</option><option>System</option></select>
          </div>
        </div>
      </div>
    </div>

    <!-- SASA -->
    <div class="aa-check-card" data-tid="sasa">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">SASA</span>
        <span class="aa-status-icon" id="aa-si-sasa"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og"><div>
          <span class="ol">Group</span>
          <select id="aa-sasa-grp"><option>Protein</option><option>System</option></select>
        </div></div>
      </div>
    </div>

    <!-- Energy -->
    <div class="aa-check-card" data-tid="energy">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">Potential Energy</span>
        <span class="aa-status-icon" id="aa-si-energy"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og"><div>
          <span class="ol">Term</span>
          <select id="aa-en-term">
            <option>Potential</option><option>Kinetic-En.</option>
            <option>Total-Energy</option><option>Temperature</option><option>Pressure</option>
          </select>
        </div></div>
      </div>
    </div>

    <!-- Distance -->
    <div class="aa-check-card" data-tid="dist">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">Distance</span>
        <span class="aa-status-icon" id="aa-si-dist"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og">
          <div><span class="ol">Group 1</span>
            <select id="aa-dist-g1"><option>Backbone</option><option>Protein</option></select>
          </div>
          <div><span class="ol">Group 2</span>
            <select id="aa-dist-g2"><option>non-Water</option><option>System</option></select>
          </div>
        </div>
      </div>
    </div>

    <!-- DSSP — no per-tool options -->
    <div class="aa-check-card" data-tid="dssp">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">DSSP (Secondary Structure)</span>
        <span class="aa-status-icon" id="aa-si-dssp"></span>
      </label>
    </div>

    <!-- PCA -->
    <div class="aa-check-card" data-tid="pca">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">PCA Clustering</span>
        <span class="aa-status-icon" id="aa-si-pca"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og">
          <div><span class="ol">Group</span>
            <select id="aa-pca-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
          </div>
          <div><span class="ol">Clusters (k)</span>
            <select id="aa-pca-k">
              <option value="2">2</option><option value="3" selected>3</option>
              <option value="4">4</option><option value="5">5</option>
            </select>
          </div>
        </div>
      </div>
    </div>

    <!-- FEL -->
    <div class="aa-check-card" data-tid="fel">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">Free Energy Landscape</span>
        <span class="aa-status-icon" id="aa-si-fel"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div class="og">
          <div><span class="ol">Group</span>
            <select id="aa-fel-grp"><option>Backbone</option><option>C-alpha</option><option>Protein</option></select>
          </div>
          <div><span class="ol">PC1 target</span>
            <input id="aa-fel-pc1" type="number" step="0.01" placeholder="auto"/>
          </div>
          <div><span class="ol">PC2 target</span>
            <input id="aa-fel-pc2" type="number" step="0.01" placeholder="auto"/>
          </div>
        </div>
      </div>
    </div>

    <!-- ProLIF Interactions -->
    <div class="aa-check-card" data-tid="prolif">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">🔗 ProLIF Interactions</span>
        <span class="aa-status-icon" id="aa-si-prolif"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div style="background:#fff0f6;border:1px solid #f9a8d4;border-radius:7px;padding:6px 10px;font-size:.71rem;color:#9d174d;margin-bottom:6px">
          Requires: <code>pip install prolif MDAnalysis</code>
        </div>
        <div class="og">
          <div><span class="ol">Ligand resname</span>
            <input type="text" id="aa-plf-lig" placeholder="e.g. LIG" style="font-family:var(--mono);font-size:.8rem;width:80px"/>
          </div>
          <div><span class="ol">Ligand resid</span>
            <input type="text" id="aa-plf-resid" placeholder="e.g. 1" style="font-family:var(--mono);font-size:.8rem;width:60px"/>
          </div>
          <div><span class="ol">Occupancy cutoff (%)</span>
            <input type="number" id="aa-plf-cutoff" value="30" min="0" max="100" style="width:60px"/>
          </div>
          <div><span class="ol">Every N frames</span>
            <input type="number" id="aa-plf-step" value="2" min="1" style="width:55px"/>
          </div>
          <div><span class="ol">Protein radius (Å)</span>
            <input type="number" id="aa-plf-radius" value="20" min="1" style="width:60px"/>
          </div>
        </div>
      </div>
    </div>

    <!-- Single Residue Interactions -->
    <div class="aa-check-card" data-tid="single_res">
      <label class="aa-card-header">
        <input type="checkbox" onchange="aaToggleCard(this)"/>
        <span class="aa-check-label">🔍 Single Residue Interactions</span>
        <span class="aa-status-icon" id="aa-si-single_res"></span>
      </label>
      <div class="aa-tool-opts" style="display:none">
        <div style="background:#eff6ff;border:1px solid #93c5fd;border-radius:7px;padding:6px 10px;font-size:.71rem;color:#1e40af;margin-bottom:6px">
          Uses a PDB file (not trajectory). Requires: <code>pip install MDAnalysis</code>
        </div>
        <div class="og">
          <div><span class="ol">PDB file path</span>
            <div class="file-row">
              <input type="text" id="aa-sr-pdb" placeholder="complex.pdb" style="font-family:var(--mono);font-size:.78rem;min-width:160px"/>
              <button class="btn btn-ghost btn-sm" onclick="pickFile('aa-sr-pdb','pdb')">Browse</button>
            </div>
          </div>
          <div><span class="ol">Target residue ID</span>
            <input type="number" id="aa-sr-resid" value="1" style="width:70px"/>
          </div>
          <div><span class="ol">Cutoff (Å)</span>
            <input type="number" id="aa-sr-cutoff" value="5.0" step="0.5" style="width:60px"/>
          </div>
        </div>
      </div>
    </div>

  </div>
  <div class="action-bar">
    <button class="btn btn-primary" id="aa-run-btn" onclick="aaRunAll()">⚡ Run Selected</button>
    <button class="btn btn-danger btn-sm" id="aa-stop-btn" onclick="aaStop()" style="display:none">■ Stop</button>
  </div>
  <div id="aa-progress-wrap" style="display:none;margin-top:12px">
    <div class="aa-progress-bar"><div class="aa-progress-fill" id="aa-prog-fill" style="width:0%"></div></div>
    <div class="aa-progress-label" id="aa-prog-label">Starting…</div>
  </div>
</div>

<div id="aa-results-wrap" style="display:none">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">
    <div class="sec" style="margin-bottom:0">Results</div>
    <button class="btn btn-ghost btn-sm" id="aa-report-btn" onclick="aaSaveReport()"
      style="display:flex;align-items:center;gap:5px;padding:6px 14px;border:1.5px solid var(--accent);color:var(--accent);font-weight:600">
      📄 Save Report (PDF)
    </button>
  </div>
  <div class="aa-results-grid" id="aa-results-grid"></div>
</div>

</div><!-- /autoanalysis -->
</div><!-- .shell -->

<script>
// ── State ──
let _pipeJob = null, _anJob = null
let _pipeTimer = null, _anTimer = null  // interval handles
let _tool = 'equil_all'
let _useGpu = false, _doPbc = true, _anPbc = true
let _lastXvg = null
let _doneRuns = []   // [{outdir,fit_xtc,md_tpr,md_edr}]
let _charts  = {}
let _toolResults = {}   // {tid: {result, renderer}} — stores last result per tool
const STEPS = [
  ['split','Split PDB'],['param_lig','Parameterise Ligand'],
  ['tleap','tleap'],['parmed','parmed → GROMACS'],
  ['gro_files','Create .gro files'],['pdb2gmx','pdb2gmx (protein)'],
  ['topology','Assemble topology'],['complex','Build complex.gro'],
  ['mdp','Write MDP files'],['solvate','Box + Solvate + Ions'],
  ['em','Energy Minimisation'],['nvt','NVT Equilibration'],
  ['npt','NPT Equilibration'],['md','Production MD'],['pbc','PBC Correction'],
]

// ── Tabs ──
function switchTab(id, btn) {
  document.querySelectorAll('.pane').forEach(p => p.classList.remove('active'))
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'))
  const pane = document.getElementById('pane-' + id)
  if (pane) pane.classList.add('active')
  if (btn)  btn.classList.add('active')
}

// ── Project path ──
function updateProjPath() {
  const base = document.getElementById('base-dir').value.trim() || '.'
  const name = document.getElementById('proj-name').value.trim()
  const pdb  = document.getElementById('pdb-path').value.trim()
  let path = base
  if (name)     path = base.replace(/\/+$/,'') + '/' + name
  else if (pdb) path = base.replace(/\/+$/,'') + '/' + pdb.split('/').pop().replace(/\.pdb$/i,'') + '_run'
  document.getElementById('proj-display').textContent = path || '—'
}
function getOutdir() {
  const base = document.getElementById('base-dir').value.trim() || '.'
  const name = document.getElementById('proj-name').value.trim()
  const pdb  = document.getElementById('pdb-path').value.trim()
  if (name) return base.replace(/\/+$/,'') + '/' + name
  if (pdb)  return base.replace(/\/+$/,'') + '/' + pdb.split('/').pop().replace(/\.pdb$/i,'') + '_run'
  return 'gmx_output'
}

// ── Time display ──
function showTime(inp, id) {
  const v = parseInt(inp.value) || 0
  const ps = v * 0.002, ns = ps / 1000
  const el = document.getElementById(id)
  if (!el) return
  let txt
  if (ns >= 1) txt = `${+ns.toPrecision(4)} ns`
  else if (ps >= 1) txt = `${+ps.toPrecision(4)} ps`
  else txt = `${ps.toFixed(4)} ps`
  el.textContent = txt
  el.style.color = ns >= 1 ? 'var(--accent)' : 'var(--text-xs)'
}
;['em','nvt','npt','md'].forEach(k => {
  const el = document.getElementById(k+'-steps')
  if (el) showTime(el, k+'-t')
})

// ── GPU ──
function setGpu(on) {
  _useGpu = on
  document.getElementById('gpu-on-btn').classList.toggle('active', on)
  document.getElementById('gpu-off-btn').classList.toggle('active', !on)
  document.getElementById('gpu-id-wrap').style.display = on ? '' : 'none'
  if (on) fetchGpuInfo()
  else    document.getElementById('gpu-info-box').style.display = 'none'
  updatePreview()
}

// ── Shared CUDA detection — callable from any tab ──
async function detectCudaFor(boxId) {
  const box = document.getElementById(boxId)
  if (!box) return null
  box.style.display = ''; box.textContent = '⟳ Detecting…'
  box.style.color = 'var(--text-sm)'
  box.style.background = 'var(--bg)'; box.style.borderColor = 'var(--border)'
  try {
    const r = await fetch('/api/gpu-info', {method:'POST'})
    const d = await r.json()
    let txt = d.cuda ? `✓ CUDA ${d.cuda}  ` : '✗ No CUDA  '
    if (d.gpus && d.gpus.length)
      d.gpus.forEach(g => { txt += `GPU ${g.id}: ${g.name} (${g.vram_mb} MB)  ` })
    else txt += 'No NVIDIA GPU detected'
    box.textContent = txt
    if (d.auto_detected) {
      box.style.color='var(--green)';box.style.background='var(--green-lt)';box.style.borderColor='#6ee7b7'
    } else {
      box.style.color='var(--amber)';box.style.background='var(--amber-lt)';box.style.borderColor='#fcd34d'
    }
    return d
  } catch(e) {
    box.textContent = '✗ Detection failed'
    box.style.color='var(--red)';box.style.background='var(--red-lt)';box.style.borderColor='#fca5a5'
    return null
  }
}

async function fetchGpuInfo() {
  const d = await detectCudaFor('gpu-info-box')
  if (d && d.auto_detected && !_useGpu) setGpu(true)
}

// GPU info is fetched on demand (⚡ Detect CUDA button) — not on page load,
// to avoid slowing down initial tab rendering when nvidia-smi is absent/slow.

function updatePreview() {
  const nt = document.getElementById('cpu-threads').value || '0'
  const gid = document.getElementById('gpu-id')?.value || '0'
  let cmd = 'gmx mdrun -deffnm md'
  if (nt && nt!='0') cmd += ` -ntomp ${nt}`
  if (_useGpu) cmd += ` -ntmpi 1 -gpu_id ${gid}`
  document.getElementById('mdrun-preview').textContent = '$ ' + cmd
}
document.getElementById('cpu-threads').addEventListener('input', updatePreview)
updatePreview()

// ── PBC ──
function setPbc(on) {
  _doPbc = on
  document.getElementById('pbc-yes').classList.toggle('active', on)
  document.getElementById('pbc-no').classList.toggle('active', !on)
}
function setAnPbc(on) {
  _anPbc = on
  document.getElementById('an-pbc-yes').classList.toggle('active', on)
  document.getElementById('an-pbc-no').classList.toggle('active', !on)
}

// ── File/dir pickers ──
async function pickFile(id, kind) {
  const r = await fetch('/api/pick-file',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind})})
  const d = await r.json()
  if (d.path) { document.getElementById(id).value = d.path; updateProjPath() }
}
async function pickDir(id) {
  const r = await fetch('/api/pick-dir',{method:'POST'})
  const d = await r.json()
  if (d.path) { document.getElementById(id).value = d.path; updateProjPath() }
}

// ── Auto-detect (runs automatically on browse/type, also callable via button) ──
async function autoDetect() {
  const pdb = document.getElementById('pdb-path').value.trim()
  if (!pdb) { alert('Enter a PDB path first.'); return }
  const btn = document.getElementById('detect-btn')
  const msg = document.getElementById('detect-msg')
  btn.disabled = true; btn.textContent = '⟳ Detecting…'
  msg.textContent = 'Scanning PDB for HETATM residues and computing charges…'
  try {
    const r = await fetch('/api/detect-hetatm',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({pdb})})
    const d = await r.json()
    if (d.error) { msg.textContent = 'Error: ' + d.error; return }
    if (!d.residues.length) {
      msg.textContent = 'No non-solvent HETATM residues found in PDB.'
      document.getElementById('mol-area').style.display = 'none'; return
    }
    const knownCofs = new Set(d.known_cofactors || [])
    msg.textContent = `✓ Found ${d.residues.length} residue(s): ${d.residues.join(', ')} — charges auto-detected`
    buildMolGrid(d.residues, d.charges || {}, knownCofs)
    updateProjPath()
  } finally {
    btn.disabled = false; btn.textContent = '⚡ Auto-detect'
  }
}

// Also auto-detect when PDB path changes (after Browse)
document.getElementById('pdb-path').addEventListener('change', () => {
  if (document.getElementById('pdb-path').value.trim()) autoDetect()
})

function buildMolGrid(residues, charges, knownCofactors) {
  knownCofactors = knownCofactors || new Set()
  const area = document.getElementById('mol-area')
  const grid = document.getElementById('mol-grid')
  grid.innerHTML = ''
  area.style.display = ''
  let ligandAssigned = false
  residues.forEach((rn, i) => {
    const tile = document.createElement('div')
    // Auto-classify: known cofactors always Cofactor; first unknown → Ligand
    let role
    if (knownCofactors.has(rn)) {
      role = 'Cofactor'
    } else if (!ligandAssigned) {
      role = 'Ligand'; ligandAssigned = true
    } else {
      role = 'Cofactor'
    }
    tile.className = `mol-tile selected ${role.toLowerCase()}-role`
    tile.dataset.resname = rn
    tile.dataset.role    = role
    tile.dataset.selected = 'true'
    tile.dataset.knownCofactor = knownCofactors.has(rn) ? 'true' : 'false'
    const q = charges[rn] ?? 0
    tile.innerHTML = `
      <div><span class="mol-name">${rn}</span>
        <span class="mol-badge" id="badge-${rn}">${role}</span></div>
      <div class="mol-q">
        <label>q</label>
        <input type="number" value="${q}" step="1" id="q-${rn}"
               onclick="event.stopPropagation()"
               style="${q!==0?'background:#fef3c7;border-color:#f59e0b':''}"/>
      </div>`
    tile.addEventListener('click', () => toggleMol(tile))
    grid.appendChild(tile)
  })
}

function toggleMol(tile) {
  tile.dataset.selected = tile.dataset.selected === 'true' ? 'false' : 'true'
  tile.classList.toggle('selected', tile.dataset.selected === 'true')
  reassignRoles()
}

function reassignRoles() {
  let ligandAssigned = false
  document.querySelectorAll('.mol-tile').forEach(tile => {
    if (tile.dataset.selected !== 'true') return
    const isKnownCof = tile.dataset.knownCofactor === 'true'
    const role = (!ligandAssigned && !isKnownCof) ? 'Ligand' : 'Cofactor'
    if (role === 'Ligand') ligandAssigned = true
    tile.dataset.role = role
    tile.className = `mol-tile selected ${role.toLowerCase()}-role`
    const b = document.getElementById('badge-' + tile.dataset.resname)
    if (b) b.textContent = role
  })
}

// ── Timeline ──
function buildTimeline() {
  const tl = document.getElementById('timeline')
  tl.innerHTML = ''
  // Legend
  const leg = document.createElement('div')
  leg.className = 'tl-legend'
  leg.innerHTML = `
    <span class="tl-legend-item"><span class="tl-legend-swatch pending">○</span>Waiting</span>
    <span class="tl-legend-item"><span class="tl-legend-swatch running">⟳</span>Running</span>
    <span class="tl-legend-item"><span class="tl-legend-swatch done">✓</span>Done</span>
    <span class="tl-legend-item"><span class="tl-legend-swatch error">✗</span>Error</span>`
  tl.appendChild(leg)
  STEPS.forEach(([sid, label]) => {
    const item = document.createElement('div')
    item.className = 'tl-item'
    item.innerHTML = `<div class="tl-dot pending" id="tl-${sid}">○</div>
      <div class="tl-label pending" id="tll-${sid}">${label}</div>`
    tl.appendChild(item)
  })
}

function updateTimeline(ss) {
  if (!ss) return
  let done = 0, total = STEPS.length
  STEPS.forEach(([sid]) => {
    const dot = document.getElementById('tl-' + sid)
    const lbl = document.getElementById('tll-' + sid)
    if (!dot) return
    const st = ss[sid] || 'pending'
    dot.className = 'tl-dot ' + st
    lbl.className = 'tl-label ' + st
    if (st === 'done')         dot.innerHTML = '✓'
    else if (st === 'running') dot.innerHTML = '<span class="tl-icon">⟳</span>'
    else if (st === 'error')   dot.innerHTML = '✗'
    else                       dot.innerHTML = '○'
    if (st==='done'||st==='error') done++
  })
  const ctr = document.getElementById('step-counter')
  if (ctr) ctr.textContent = `${done} / ${total} steps (${Math.round(done/total*100)}%)`
}

// ── Console ──
function conWrite(el, logs) {
  el.innerHTML = logs.map(({tag,msg}) => {
    const e = msg.replace(/&/g,'&amp;').replace(/</g,'&lt;')
    const c = {error:'err',warn:'warn',ok:'ok',header:'hdr',quote:'quote'}[tag]||'cmd'
    return `<span class="${c}">${e}</span>`
  }).join('\n')
  el.scrollTop = el.scrollHeight
}

// ── Poll ──
const _reviewPrompts = new Set()
async function handleJobConfirmation(jid, d, statusId) {
  const review = d.confirmation
  if (!review || _reviewPrompts.has(review.id)) return
  _reviewPrompts.add(review.id)
  const status = document.getElementById(statusId)
  if (status) status.textContent = 'Waiting for warning review...'
  const details = (review.issues || [])
    .map(x => `[${String(x.tag).toUpperCase()}] ${x.msg}`).join('\n')
  const proceed = window.confirm(
    `GROMACS produced red/yellow output during ${review.description}.\n\n` +
    `${details}\n\nContinue this run anyway?`
  )
  try {
    await fetch('/api/confirm/' + jid, {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({proceed})})
    if (status) status.textContent = proceed ? 'Continuing after review...' : 'Stopping after review...'
  } catch(e) {
    _reviewPrompts.delete(review.id)
    if (status) status.textContent = 'Could not submit review decision.'
  }
}

function poll(jid, opts) {
  const {conEl, onDone, progFill, progLabel, timerRef} = opts
  if (timerRef.h) clearInterval(timerRef.h)
  const t = setInterval(async () => {
    let d
    try { const r = await fetch('/api/status/'+jid); d = await r.json() }
    catch(e) { return }
    if (conEl) conWrite(conEl, d.log || [])
    if (d.confirmation) await handleJobConfirmation(jid, d, 'run-status')
    if (progFill && d.progress) {
      const [s, tot, lbl] = d.progress
      const pct = tot > 0 ? Math.round(s/tot*100) : 0
      progFill.style.width = pct + '%'
      if (progLabel) {
        let dc=0, tc=0
        if (d.step_states) {
          const vals = Object.values(d.step_states)
          tc = vals.length
          dc = vals.filter(v => v==='done'||v==='error').length
        }
        progLabel.textContent = (lbl||'—') + (tc ? ` (${dc}/${tc} steps)` : '')
      }
    }
    if (d.step_states) updateTimeline(d.step_states)
    if (d.status !== 'running') {
      clearInterval(t); timerRef.h = null
      if (onDone) onDone(d)
    }
  }, 900)
  timerRef.h = t
}

async function stopJob() {
  if (_pipeTimer) { clearInterval(_pipeTimer.h); _pipeTimer.h = null }
  if (_pipeJob) {
    await fetch('/api/stop/'+_pipeJob, {method:'POST'})
    _pipeJob = null
  }
  resetPipeBtn()
  document.getElementById('stop-btn').style.display = 'none'
  document.getElementById('run-status').textContent = '■ Stopped'
}
async function stopAnalysis() {
  if (_anTimer) { clearInterval(_anTimer.h); _anTimer.h = null }
  if (_anJob) {
    await fetch('/api/stop/'+_anJob, {method:'POST'})
    _anJob = null
  }
  resetAnBtn()
  document.getElementById('an-stop-btn').style.display = 'none'
  document.getElementById('an-prolif-run-btn').disabled = false
  document.getElementById('an-sr-run-btn').disabled = false
  document.getElementById('an-status').textContent = '■ Stopped'
}

// ── Run Pipeline ──
// ── Pipeline Step Command Overrides ──────────────────────────────
const _PIPE_CMD_SS_KEY = 'gmx_pipe_step_overrides'
let _pipeStepOverrides = (() => {
  try { return JSON.parse(sessionStorage.getItem(_PIPE_CMD_SS_KEY) || '{}') } catch { return {} }
})()

const PIPE_EDIT_STEPS = [
  { id:'editconf',    label:'editconf',                 hint:'Create periodic box'           },
  { id:'solvate',     label:'solvate',                  hint:'Add water molecules'            },
  { id:'grompp_ions', label:'grompp (ions)',             hint:'Prepare for ion insertion'     },
  { id:'genion',      label:'genion',                   hint:'Add counter-ions to neutralise' },
  { id:'grompp_em',   label:'grompp (EM)',               hint:'Prepare energy minimisation'   },
  { id:'mdrun_em',    label:'mdrun (Energy Min.)',       hint:'Run energy minimisation'        },
  { id:'grompp_nvt',  label:'grompp (NVT)',              hint:'Prepare NVT equilibration'     },
  { id:'mdrun_nvt',   label:'mdrun (NVT)',               hint:'Run NVT equilibration'          },
  { id:'grompp_npt',  label:'grompp (NPT)',              hint:'Prepare NPT equilibration'     },
  { id:'mdrun_npt',   label:'mdrun (NPT)',               hint:'Run NPT equilibration'          },
  { id:'grompp_md',   label:'grompp (Production)',       hint:'Prepare production MD'          },
  { id:'mdrun_md',    label:'mdrun (Production)',        hint:'Run production MD'              },
  { id:'pbc1',        label:'PBC correction — pass 1',  hint:'trjconv -pbc mol -center'       },
  { id:'pbc2',        label:'PBC correction — pass 2',  hint:'trjconv -fit rot+trans'         },
]

function _savePipeOverrideStore() {
  try { sessionStorage.setItem(_PIPE_CMD_SS_KEY, JSON.stringify(_pipeStepOverrides)) } catch {}
}

function _updatePipeCmdBadge() {
  const count = Object.values(_pipeStepOverrides).filter(v => v.cmd).length
  const badge = document.getElementById('pipe-cmd-badge')
  if (!badge) return
  badge.style.display = count > 0 ? '' : 'none'
  badge.textContent   = count + ' modified'
}
_updatePipeCmdBadge()

// Escape HTML entities so user-controlled strings are safe inside innerHTML
function _escH(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

function buildDefaultPipeCmd(stepId) {
  const outdir  = getOutdir() || '<sim_dir>'
  const boxtype = document.getElementById('boxtype')?.value || 'dodecahedron'
  const boxdist = document.getElementById('boxdist')?.value || '1.0'
  const wm      = (document.getElementById('water')?.value || 'tip3p').split(' ')[0]
  // opc/opc3 use a custom equilibrated box, not spc216
  const wBox    = {'tip3p':'spc216.gro','spc':'spc216.gro','spce':'spc216.gro',
                   'tip4p':'tip4p.gro','opc':'opc_equil.gro','opc3':'opc_equil.gro'}[wm] || 'spc216.gro'
  const d       = outdir.replace(/\/+$/, '')
  const map = {
    // -c centers the molecule in the box (matches pipeline: editconf ... -c -d ... -bt ...)
    editconf:    `gmx editconf -f ${d}/complex.gro -o ${d}/boxed.gro -c -d ${boxdist} -bt ${boxtype}`,
    solvate:     `gmx solvate -cp ${d}/boxed.gro -cs ${wBox} -o ${d}/solvated.gro -p ${d}/topol.top`,
    // no -maxwarn here — pipeline adds it dynamically only when user approves warnings
    grompp_ions: `gmx grompp -f ${d}/ions.mdp -c ${d}/solvated.gro -p ${d}/topol.top -o ${d}/ions.tpr`,
    // stdin "SOL" selects the solvent group; -n index.ndx included so custom groups resolve
    genion:      `gmx genion -s ${d}/ions.tpr -o ${d}/ionized.gro -p ${d}/topol.top -n ${d}/index.ndx -pname NA -nname CL -neutral`,
    grompp_em:   `gmx grompp -f ${d}/em.mdp -c ${d}/ionized.gro -p ${d}/topol.top -o ${d}/em.tpr`,
    mdrun_em:    `gmx mdrun -v -deffnm ${d}/em`,
    // -n index.ndx required so grompp resolves ligand/cofactor tc-grps in nvt.mdp
    grompp_nvt:  `gmx grompp -f ${d}/nvt.mdp -c ${d}/em.gro -r ${d}/em.gro -p ${d}/topol.top -n ${d}/index.ndx -o ${d}/nvt.tpr`,
    mdrun_nvt:   `gmx mdrun -deffnm ${d}/nvt`,
    grompp_npt:  `gmx grompp -f ${d}/npt.mdp -c ${d}/nvt.gro -r ${d}/nvt.gro -p ${d}/topol.top -n ${d}/index.ndx -o ${d}/npt.tpr`,
    mdrun_npt:   `gmx mdrun -deffnm ${d}/npt`,
    // no -t npt.cpt — pipeline does not include checkpoint restart in grompp_md
    grompp_md:   `gmx grompp -f ${d}/md.mdp -c ${d}/npt.gro -p ${d}/topol.top -n ${d}/index.ndx -o ${d}/md.tpr`,
    mdrun_md:    `gmx mdrun -deffnm ${d}/md`,
    // printf pipe matches pipeline; -n index.ndx enables ligand-group centering/fitting
    pbc1:        `printf 'Protein\\nSystem\\n' | gmx trjconv -s ${d}/md.tpr -f ${d}/md.xtc -o ${d}/md_noPBC.xtc -n ${d}/index.ndx -pbc mol -center`,
    pbc2:        `printf 'Backbone\\nSystem\\n' | gmx trjconv -s ${d}/md.tpr -f ${d}/md_noPBC.xtc -o ${d}/md_noPBC_fit.xtc -n ${d}/index.ndx -fit rot+trans`,
  }
  return map[stepId] || ''
}

function downloadPipeCmds() {
  const data = {}
  PIPE_EDIT_STEPS.forEach(step => {
    const ov = _pipeStepOverrides[step.id] || {}
    data[step.id] = {
      label: step.label,
      hint:  step.hint,
      cmd:   ov.cmd || buildDefaultPipeCmd(step.id),
      stdin: ov.stdin || '',
      is_override: !!ov.cmd,
    }
  })
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'})
  const url  = URL.createObjectURL(blob)
  const a    = document.createElement('a')
  a.href = url; a.download = 'pipeline_commands.json'
  document.body.appendChild(a); a.click(); document.body.removeChild(a)
  // Revoke after the browser has had a chance to initiate the download
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}

function uploadPipeCmds() {
  const inp = document.createElement('input')
  inp.type = 'file'; inp.accept = '.json'
  inp.onchange = e => {
    const file = e.target.files[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = ev => {
      try {
        const data = JSON.parse(ev.target.result)
        let count = 0
        Object.entries(data).forEach(([sid, val]) => {
          if (!PIPE_EDIT_STEPS.find(s => s.id === sid)) return
          const defCmd = buildDefaultPipeCmd(sid)
          const cmd = (val.cmd || '').trim()
          if (cmd && cmd !== defCmd) {
            _pipeStepOverrides[sid] = { cmd, stdin: val.stdin || '' }
            count++
          } else {
            delete _pipeStepOverrides[sid]
          }
        })
        _savePipeOverrideStore()
        _updatePipeCmdBadge()
        // Only open/refresh modal if it is already visible; otherwise just update badge
        const modal = document.getElementById('pipe-cmd-modal-bg')
        if (modal && modal.style.display !== 'none') {
          openPipeEditCmds()
        }
        alert(`Loaded ${count} command override(s) from file.`)
      } catch(err) {
        alert('Failed to parse commands file: ' + err.message)
      }
    }
    reader.readAsText(file)
  }
  document.body.appendChild(inp); inp.click(); document.body.removeChild(inp)
}

// Per-step stdin presets: each entry is [display label, actual value sent as stdin]
// Steps absent from this map (or with null) show NO stdin control at all.
// Steps with presets show a dropdown; selecting "Custom…" reveals a free-text fallback.
const PIPE_STDIN_PRESETS = {
  genion: [
    ['SOL — replace solvent molecules (default)', 'SOL'],
    ['Water — alternative solvent group name',    'Water'],
  ],
  pbc1: [
    ['Protein → System  (center on protein, output whole system — default)', 'Protein\\nSystem'],
    ['non-Water → System  (center on ligand+protein complex)',                'non-Water\\nSystem'],
    ['Backbone → System',                                                     'Backbone\\nSystem'],
    ['System → System',                                                       'System\\nSystem'],
  ],
  pbc2: [
    ['Backbone → System  (fit on backbone, output whole system — default)',   'Backbone\\nSystem'],
    ['Protein → System  (fit on all protein heavy atoms)',                    'Protein\\nSystem'],
    ['C-alpha → System  (fit on Cα only)',                                    'C-alpha\\nSystem'],
    ['non-Water → System  (fit on protein + ligand)',                         'non-Water\\nSystem'],
    ['System → System',                                                       'System\\nSystem'],
  ],
  // Steps below have no meaningful stdin — omit them so no control is shown
}
const PIPE_STDIN_CUSTOM_SENTINEL = '__custom__'

function _buildStdinDropdown(stepId, currentStdin) {
  const presets = PIPE_STDIN_PRESETS[stepId]
  if (!presets) {
    // No stdin presets for this step — hide the control entirely
    // Still emit the hidden field so savePipeCmds always finds pstdin-{id}
    return `<input type="hidden" id="pstdin-${_escH(stepId)}" value=""/>`
  }

  // Determine which preset matches the saved stdin (or fall back to custom)
  const matchedPreset = presets.find(([, val]) => val === currentStdin)
  const isCustom = !matchedPreset && currentStdin !== ''
  const selectVal = isCustom ? PIPE_STDIN_CUSTOM_SENTINEL : (matchedPreset ? matchedPreset[1] : presets[0][1])

  const optionsHtml = presets.map(([label, val], i) =>
    `<option value="${_escH(val)}" ${selectVal === val ? 'selected' : ''}>${i + 1}. ${_escH(label)}</option>`
  ).join('') +
  `<option value="${PIPE_STDIN_CUSTOM_SENTINEL}" ${isCustom ? 'selected' : ''}>Custom…</option>`

  const customDisplay = isCustom ? '' : 'none'
  const customVal = isCustom ? currentStdin : ''

  return `
    <select id="pstdin-sel-${_escH(stepId)}"
      onchange="_onStdinSelectChange('${_escH(stepId)}')"
      style="width:100%;margin-top:3px;font-family:var(--mono);font-size:.73rem;
             padding:5px 8px;border:1px solid var(--border);border-radius:6px;
             background:var(--bg);cursor:pointer">
      ${optionsHtml}
    </select>
    <input type="text" id="pstdin-custom-${_escH(stepId)}"
      value="${_escH(customVal)}"
      style="width:100%;margin-top:4px;font-family:var(--mono);font-size:.73rem;
             padding:5px 8px;border:1px solid var(--border);border-radius:6px;
             background:var(--bg);display:${customDisplay}"
      placeholder='e.g. Protein\\nSystem (use \\n to separate lines)'/>
    <input type="hidden" id="pstdin-${_escH(stepId)}" value="${_escH(selectVal === PIPE_STDIN_CUSTOM_SENTINEL ? customVal : selectVal)}"/>`
}

function _onStdinSelectChange(stepId) {
  const sel    = document.getElementById('pstdin-sel-' + stepId)
  const custom = document.getElementById('pstdin-custom-' + stepId)
  const hidden = document.getElementById('pstdin-' + stepId)
  if (!sel) return
  if (sel.value === PIPE_STDIN_CUSTOM_SENTINEL) {
    if (custom) custom.style.display = ''
    if (hidden) hidden.value = custom ? custom.value : ''
    if (custom) custom.oninput = () => { if (hidden) hidden.value = custom.value }
  } else {
    if (custom) custom.style.display = 'none'
    if (hidden) hidden.value = sel.value
  }
}

function openPipeEditCmds() {
  const list = document.getElementById('pipe-cmd-steps-list')
  list.innerHTML = ''
  PIPE_EDIT_STEPS.forEach(step => {
    const ov      = _pipeStepOverrides[step.id] || {}
    const mod     = !!ov.cmd
    const defCmd  = buildDefaultPipeCmd(step.id)
    const dispCmd = ov.cmd || defCmd
    const savedStdin = (ov.stdin || '').replace(/\n/g, '\\n')

    const row = document.createElement('div')
    row.style.cssText = 'border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin-bottom:8px'
    row.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px">
        <span style="font-size:.82rem;font-weight:600;color:var(--text-hd)">${_escH(step.label)}
          ${mod ? '<span style="font-size:.63rem;color:var(--accent);font-weight:700;background:var(--accent-lt);border-radius:6px;padding:1px 6px;margin-left:5px">modified</span>' : ''}
        </span>
        <span style="font-size:.68rem;color:var(--text-xs)">${_escH(step.hint)}</span>
      </div>
      <label style="font-size:.71rem;font-weight:600;color:var(--text-sm)">Command
        ${!mod ? '<span style="font-size:.62rem;font-weight:400;color:var(--text-xs);margin-left:4px">(auto-generated — edit to override)</span>' : ''}
      </label>
      <textarea id="pcmd-${_escH(step.id)}" rows="2" spellcheck="false"
        style="width:100%;margin:3px 0 6px;font-family:var(--mono);font-size:.73rem;
               padding:6px 8px;border:1px solid var(--border);border-radius:6px;resize:vertical;
               background:var(--bg);${!mod ? 'color:var(--text-xs)' : ''}"
        oninput="this.style.color=''"
        placeholder="${_escH(defCmd || 'Leave blank to use the auto-generated command')}"
      >${_escH(dispCmd)}</textarea>
      ${PIPE_STDIN_PRESETS[step.id] ? `<label style="font-size:.71rem;font-weight:600;color:var(--text-sm);margin-top:2px;display:block">Stdin</label>` : ''}
      ${_buildStdinDropdown(step.id, savedStdin)}`
    list.appendChild(row)
    // Wire up custom input live-sync after DOM insertion
    _onStdinSelectChange(step.id)
  })
  document.getElementById('pipe-cmd-modal-bg').style.display = ''
}

function closePipeEditCmds() {
  document.getElementById('pipe-cmd-modal-bg').style.display = 'none'
}

function savePipeCmds() {
  PIPE_EDIT_STEPS.forEach(step => {
    const cmd   = (document.getElementById('pcmd-' + step.id)?.value   || '').trim()
    const stdin = (document.getElementById('pstdin-' + step.id)?.value || '').trim()
    const defCmd = buildDefaultPipeCmd(step.id)
    if (cmd && cmd !== defCmd) {
      _pipeStepOverrides[step.id] = { cmd, stdin }
    } else {
      delete _pipeStepOverrides[step.id]
    }
  })
  _savePipeOverrideStore()
  _updatePipeCmdBadge()
  closePipeEditCmds()
}

function resetAllPipeCmds() {
  if (!confirm('Reset all pipeline command overrides to defaults?')) return
  _pipeStepOverrides = {}
  _savePipeOverrideStore()
  _updatePipeCmdBadge()
  openPipeEditCmds()
}

async function runPipeline() {
  const pdb = document.getElementById('pdb-path').value.trim()
  if (!pdb) { alert('Select a PDB file first.'); return }
  const tiles = [...document.querySelectorAll('.mol-tile[data-selected="true"]')]
  if (!tiles.length) { alert('Click ⚡ Auto-detect first to identify ligand/cofactors.'); return }
  let ligand='', nc_lig='0', cofactors=[]
  tiles.forEach(t => {
    const rn = t.dataset.resname
    const q  = (document.getElementById('q-'+rn)||{value:'0'}).value
    if (t.dataset.role === 'Ligand') { ligand = rn; nc_lig = q }
    else cofactors.push({name:rn, charge:q})
  })
  if (!ligand) { alert('No ligand identified.'); return }

  const cfg = {
    input: pdb, ligand, nc_lig, cofactors,
    remove_water: document.getElementById('remove-water').checked,
    ph:   parseFloat(document.getElementById('ph').value),
    forcefield: document.getElementById('ff').value,
    cgenff_mol2: document.getElementById('cgenff-mol2').value.trim(),
    cgenff_str: document.getElementById('cgenff-str').value.trim(),
    water: document.getElementById('water').value.split(' ')[0],
    boxtype: document.getElementById('boxtype').value,
    boxdist: document.getElementById('boxdist').value,
    temperature: parseInt(document.getElementById('temp').value),
    pressure: parseFloat(document.getElementById('pres').value),
    em_steps:  parseInt(document.getElementById('em-steps').value),
    nvt_steps: parseInt(document.getElementById('nvt-steps').value),
    npt_steps: parseInt(document.getElementById('npt-steps').value),
    md_steps:  parseInt(document.getElementById('md-steps').value),
    outdir: getOutdir(),
    n_runs: parseInt(document.getElementById('n-runs').value)||1,
    skip_md: document.getElementById('skip-md').checked,
    skip_production: document.getElementById('skip-prod').checked,
    do_pbc: _doPbc,
    use_gpu: _useGpu,
    cpu_threads: parseInt(document.getElementById('cpu-threads').value)||0,
    gpu_id: document.getElementById('gpu-id')?.value||'0',
    ignored_errors: getIgnoredErrors('pipe'),
    step_overrides: Object.fromEntries(
      Object.entries(_pipeStepOverrides)
        .filter(([, v]) => v.cmd)
        .map(([k, v]) => [k, {
          cmd:   v.cmd,
          stdin: v.stdin ? v.stdin.replace(/\\n/g, '\n') : null,
        }])
    ),
  }

  document.getElementById('run-btn').disabled = true
  document.getElementById('run-spin').style.display = ''
  document.getElementById('stop-btn').style.display = ''
  document.getElementById('run-output').style.display = ''
  document.getElementById('prog-wrap').style.display = ''
  document.getElementById('run-chips').innerHTML = ''
  document.getElementById('run-status').textContent = 'Running…'
  buildTimeline()

  const res = await fetch('/api/run-pipeline',{method:'POST',
    headers:{'Content-Type':'application/json'}, body:JSON.stringify(cfg)})
  const {job_id, error} = await res.json()
  if (error) {
    document.getElementById('run-console').innerHTML = `<span class="err">[ERROR] ${error}</span>`
    resetPipeBtn(); return
  }
  _pipeJob = job_id
  _pipeTimer = {h:null}
  poll(job_id, {
    conEl: document.getElementById('run-console'),
    progFill: document.getElementById('prog-fill'),
    progLabel: document.getElementById('prog-label'),
    timerRef: _pipeTimer,
    onDone: d => {
      resetPipeBtn()
      document.getElementById('stop-btn').style.display = 'none'
      _doneRuns = []
      if (d.status==='done' && d.result) {
        document.getElementById('run-status').textContent = '✓ Done!'
        ;(d.result.runs||[]).forEach((run,i) => {
          _doneRuns.push(run)
          const chip = document.createElement('span')
          chip.className = 'chip ok'
          chip.textContent = `✓ Run ${i+1}: ${run.outdir}`
          document.getElementById('run-chips').appendChild(chip)
        })
        if (_doneRuns.length) {
          const last = _doneRuns[_doneRuns.length-1]
          if (last.fit_xtc) document.getElementById('an-traj').value = last.fit_xtc
          if (last.md_tpr)  document.getElementById('an-tpr').value  = last.md_tpr
          if (last.md_edr)  document.getElementById('an-edr').value  = last.md_edr
        }
        // Auto-fill AA tab if fields are empty
        if (_doneRuns.length) {
          const _r0 = _doneRuns[0]
          const _aaTrajEl = document.getElementById('aa-traj')
          if (_aaTrajEl && !_aaTrajEl.value) {
            if (_r0.fit_xtc) _aaTrajEl.value = _r0.fit_xtc
            const _aaTprEl = document.getElementById('aa-tpr')
            const _aaEdrEl = document.getElementById('aa-edr')
            if (_aaTprEl && _r0.md_tpr) _aaTprEl.value = _r0.md_tpr
            if (_aaEdrEl && _r0.md_edr) _aaEdrEl.value = _r0.md_edr
          }
        }
      } else {
        document.getElementById('run-status').textContent = '✗ Failed'
        const f = document.createElement('span')
        f.className='chip fail'; f.textContent='✗ Failed — see log'
        document.getElementById('run-chips').appendChild(f)
      }
    }
  })
}

function resetPipeBtn() {
  document.getElementById('run-btn').disabled = false
  document.getElementById('run-spin').style.display = 'none'
}

// ── Analysis ──
const TOOL_OPTS = {
  rmsd:      {grp:()=>document.getElementById('rmsd-grp').value},
  rmsf:      {grp:()=>document.getElementById('rmsf-grp').value},
  rg:        {grp:()=>document.getElementById('rg-grp').value},
  hbond:     {grp:()=>document.getElementById('hb-g1').value, grp2:()=>document.getElementById('hb-g2').value},
  sasa:      {grp:()=>document.getElementById('sasa-grp').value},
  energy:    {grp:()=>'Protein', eterm:()=>document.getElementById('en-term').value},
  dist:      {grp:()=>document.getElementById('dist-g1').value, grp2:()=>document.getElementById('dist-g2').value},
  pca:       {grp:()=>document.getElementById('pca-grp').value, n_clusters:()=>parseInt(document.getElementById('pca-k').value)||3},
  fel:       {grp:()=>document.getElementById('fel-grp').value,
              target_pc1:()=>{ const v=document.getElementById('fel-pc1').value; return v===''?null:parseFloat(v); },
              target_pc2:()=>{ const v=document.getElementById('fel-pc2').value; return v===''?null:parseFloat(v); }},
  dssp:      {},
  equil_all:{},
  sys_stab:{},
}

// ── Custom-command store (session-only; cleared on page load / server restart) ──
const _SS_KEY = 'gmx_custom_cmds'
let _customCmds = (() => {
  try { return JSON.parse(sessionStorage.getItem(_SS_KEY) || '{}') } catch { return {} }
})()
function _saveCustomStore() {
  try { sessionStorage.setItem(_SS_KEY, JSON.stringify(_customCmds)) } catch {}
}

// Builds the default command + stdin for each tool given current UI values.
// Mirrors the Python xvg_map exactly so the user sees the real command.
function buildDefaultCmd(tid) {
  const traj   = document.getElementById('an-traj')?.value.trim()   || '<traj>'
  const tpr    = document.getElementById('an-tpr')?.value.trim()    || '<tpr>'
  const edr    = document.getElementById('an-edr')?.value.trim()    || '<edr>'
  const outdir = document.getElementById('an-outdir')?.value.trim() || 'analysis_output'
  const o = TOOL_OPTS[tid] || {}
  const grp   = o.grp   ? o.grp()   : 'Protein'
  const grp2  = o.grp2  ? o.grp2()  : 'non-Water'
  const eterm = o.eterm ? o.eterm() : 'Potential'
  const sg    = grp.replace(/ /g,'_').replace(/\//g,'_')
  const cmds = {
    rmsd:       [`gmx rms -s ${tpr} -f ${traj} -o ${outdir}/rmsd_${sg}.xvg -tu ns`,       `${grp}\n${grp}`],
    rmsf:       [`gmx rmsf -s ${tpr} -f ${traj} -o ${outdir}/rmsf_${sg}.xvg -res`,        `${grp}`],
    rg:         [`gmx gyrate -s ${tpr} -f ${traj} -o ${outdir}/rg.xvg -tu ns`,             `${grp}`],
    hbond:      [`gmx hbond -s ${tpr} -f ${traj} -num ${outdir}/hbond.xvg`,               `${grp}\n${grp2}`],
    sasa:       [`gmx sasa -s ${tpr} -f ${traj} -o ${outdir}/sasa.xvg -tu ns`,             `${grp}`],
    energy:     [`gmx energy -f ${edr} -o ${outdir}/energy_${eterm.replace(/ /g,'_')}.xvg`, `${eterm}\n0`],
    dist:       [`gmx distance -s ${tpr} -f ${traj} -oall ${outdir}/distance.xvg`,         `${grp}\n${grp2}`],
    pca:        [`gmx covar -s ${tpr} -f ${traj} -o ${outdir}/eigenval.xvg -v ${outdir}/eigenvec.trr -last 3 -nofit`, `${grp}\n${grp}`],
    fel:        [`gmx covar + anaeig → FEL.py (external)`, `${grp}\n${grp}  (prereq for 2dproj.xvg)`],
    dssp:       [`gmx dssp -s ${tpr} -f ${traj} -num ${outdir}/dssp.xvg -sel 'Protein'`,                      ``],
    equil_all:  [`gmx energy (×4: Potential, Temperature, Pressure, Density)`,            `Runs all 4 equilibration analyses`],
    sys_stab:   [`gmx energy -f ${edr} -o ${outdir}/stab_*.xvg (×4)`,                     `Temperature/Pressure/Density/Total-Energy`],
  }
  return cmds[tid] || [null, null]
}

function _updateModifiedDot(tid) {
  const dot = document.getElementById('cmd-modified-dot')
  if (dot) dot.style.display = _customCmds[tid] ? '' : 'none'
}

// Per-tool stdin options for the Edit Command modal dropdown.
// Each entry: { label: "display text", value: "raw stdin string (\\n as literal newline sep)" }
const _CMD_STDIN_OPTS = {
  rmsd:      [
    {label:'Backbone → Backbone',          value:'Backbone\nBackbone'},
    {label:'C-alpha → C-alpha',            value:'C-alpha\nC-alpha'},
    {label:'Protein → Protein',            value:'Protein\nProtein'},
    {label:'Backbone → C-alpha',           value:'Backbone\nC-alpha'},
  ],
  rmsf:      [
    {label:'Backbone',   value:'Backbone'},
    {label:'C-alpha',    value:'C-alpha'},
    {label:'Protein',    value:'Protein'},
    {label:'System',     value:'System'},
  ],
  rg:        [
    {label:'Protein',    value:'Protein'},
    {label:'Backbone',   value:'Backbone'},
    {label:'System',     value:'System'},
  ],
  hbond:     [
    {label:'Protein → Protein',            value:'Protein\nProtein'},
    {label:'Protein → non-Water',          value:'Protein\nnon-Water'},
    {label:'Backbone → Protein',           value:'Backbone\nProtein'},
    {label:'Protein → System',             value:'Protein\nSystem'},
    {label:'System → System',              value:'System\nSystem'},
  ],
  sasa:      [
    {label:'Protein',    value:'Protein'},
    {label:'System',     value:'System'},
    {label:'non-Water',  value:'non-Water'},
  ],
  energy:    [
    {label:'Potential → quit',             value:'Potential\n0'},
    {label:'Kinetic-En. → quit',           value:'Kinetic-En.\n0'},
    {label:'Total-Energy → quit',          value:'Total-Energy\n0'},
    {label:'Temperature → quit',           value:'Temperature\n0'},
    {label:'Pressure → quit',             value:'Pressure\n0'},
  ],
  dist:      [
    {label:'Backbone → non-Water',         value:'Backbone\nnon-Water'},
    {label:'Protein → non-Water',          value:'Protein\nnon-Water'},
    {label:'Backbone → System',            value:'Backbone\nSystem'},
    {label:'Protein → System',             value:'Protein\nSystem'},
  ],
  pca:       [
    {label:'Backbone → Backbone',          value:'Backbone\nBackbone'},
    {label:'C-alpha → C-alpha',            value:'C-alpha\nC-alpha'},
    {label:'Protein → Protein',            value:'Protein\nProtein'},
  ],
  fel:       [
    {label:'Backbone → Backbone',          value:'Backbone\nBackbone'},
    {label:'C-alpha → C-alpha',            value:'C-alpha\nC-alpha'},
    {label:'Protein → Protein',            value:'Protein\nProtein'},
  ],
  dssp:      [
    {label:'Protein',    value:'Protein'},
    {label:'System',     value:'System'},
  ],
  equil_all: [
    {label:'(runs 4 energy terms — no stdin override needed)', value:''},
  ],
  sys_stab:  [
    {label:'(runs 4 stability terms — no stdin override needed)', value:''},
  ],
}

function _populateCmdStdinSel(tid, currentStdin) {
  const sel = document.getElementById('cmd-edit-stdin-sel')
  if (!sel) return
  sel.innerHTML = ''
  const opts = _CMD_STDIN_OPTS[tid] || [{label:'(no presets — tool uses no stdin)', value:''}]
  opts.forEach(o => {
    const opt = document.createElement('option')
    opt.value = o.value
    opt.textContent = o.label
    sel.appendChild(opt)
  })
  // Try to match the current stdin to one of the options; otherwise pick first
  const found = opts.find(o => o.value === (currentStdin || ''))
  sel.value = found ? found.value : (opts[0]?.value ?? '')
}

function openEditCmd() {
  const tid  = _tool
  const name = document.getElementById('tool-'+tid)?.textContent || tid
  document.getElementById('cmd-modal-title').textContent = name
  const [defCmd, defStdin] = buildDefaultCmd(tid)
  const custom = _customCmds[tid] || {}
  document.getElementById('cmd-edit-cmd').value = custom.cmd ?? defCmd ?? ''
  const currentStdin = custom.stdin ?? defStdin ?? ''
  _populateCmdStdinSel(tid, currentStdin)
  document.getElementById('cmd-edit-hint').textContent =
    'Tip: placeholders like <traj>, <tpr>, <edr> are filled automatically if left as shown.'
  document.getElementById('cmd-modal-bg').style.display = ''
}

function closeEditCmd() {
  document.getElementById('cmd-modal-bg').style.display = 'none'
}

function saveEditCmd() {
  const tid   = _tool
  const cmd   = document.getElementById('cmd-edit-cmd').value.trim()
  const stdin = document.getElementById('cmd-edit-stdin-sel').value
  const [defCmd, defStdin] = buildDefaultCmd(tid)
  if (cmd === defCmd && stdin === defStdin) {
    delete _customCmds[tid]   // identical to default — no need to store
  } else {
    _customCmds[tid] = {cmd, stdin}
  }
  _saveCustomStore()
  _updateModifiedDot(tid)
  closeEditCmd()
}

function resetEditCmd() {
  const tid = _tool
  delete _customCmds[tid]
  _saveCustomStore()
  const [defCmd, defStdin] = buildDefaultCmd(tid)
  document.getElementById('cmd-edit-cmd').value = defCmd || ''
  _populateCmdStdinSel(tid, defStdin || '')
  _updateModifiedDot(tid)
}

const _SPECIAL_TOOLS    = ['prolif', 'single_res']
const _MULTISTEP_TOOLS  = ['pca', 'fel', 'sys_stab', 'equil_all']

function selTool(tid) {
  _tool = tid
  document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'))
  document.getElementById('tool-'+tid).classList.add('active')
  document.querySelectorAll('.tp').forEach(e => e.style.display='none')
  const tp = document.getElementById('tp-'+tid)
  if (tp) tp.style.display = ''
  _updateModifiedDot(tid)
  // Show/hide standard vs special action buttons
  const isSpecial    = _SPECIAL_TOOLS.includes(tid)
  const isMultistep  = _MULTISTEP_TOOLS.includes(tid)
  document.getElementById('an-run-btn').style.display   = isSpecial ? 'none' : ''
  document.getElementById('an-edit-btn').style.display  = (isSpecial || isMultistep) ? 'none' : ''
  document.getElementById('an-prolif-run-btn').style.display   = tid==='prolif'     ? '' : 'none'
  document.getElementById('an-sr-run-btn').style.display       = tid==='single_res' ? '' : 'none'
  // Restore this tool's graph if it was previously run, otherwise hide graphs area
  if (_toolResults[tid]) {
    _toolResults[tid].renderer(_toolResults[tid].result)
  } else {
    document.getElementById('graphs-area').style.display = 'none'
  }
}

async function runAnalysis() {
  const tid    = _tool
  const traj   = document.getElementById('an-traj').value.trim()
  const tpr    = document.getElementById('an-tpr').value.trim()
  const edr    = document.getElementById('an-edr').value.trim()
  const outdir = document.getElementById('an-outdir').value.trim() || 'analysis_output'
  const edr_tools = ['energy','equil_pot','equil_temp','equil_pres','equil_dens','sys_stab']
  if (!edr_tools.includes(tid) && (!traj||!tpr)) { alert('Set trajectory and TPR paths.'); return }
  if (edr_tools.includes(tid) && !edr) { alert('Set EDR file path.'); return }

  const o = TOOL_OPTS[tid] || {}
  const grp   = o.grp   ? o.grp()   : 'Protein'
  const grp2  = o.grp2  ? o.grp2()  : 'non-Water'
  const eterm = o.eterm ? o.eterm() : 'Potential'

  // Swap to raw xtc if PBC mode off
  let eff_traj = traj
  if (!_anPbc && traj.includes('_noPBC_fit.xtc'))
    eff_traj = traj.replace('_noPBC_fit.xtc','md.xtc')

  document.getElementById('an-run-btn').disabled = true
  document.getElementById('an-spin').style.display = ''
  document.getElementById('an-stop-btn').style.display = ''
  document.getElementById('an-output').style.display = ''
  document.getElementById('an-console').innerHTML = ''
  document.getElementById('an-status').textContent = 'Running…'
  document.getElementById('graphs-area').style.display = 'none'

  // Multi-run payload
  let runs = []
  if (_doneRuns.length > 1) {
    runs = _doneRuns.map(r => ({
      outdir: r.outdir,
      fit_xtc: _anPbc ? r.fit_xtc : (r.outdir+'/md.xtc'),
      md_tpr:  r.md_tpr  || (r.outdir+'/md.tpr'),
      md_edr:  r.md_edr  || (r.outdir+'/md.edr'),
    }))
  }

  const _cc = _customCmds[tid]
  const body = {tid, traj:eff_traj, tpr, edr, outdir, grp, grp2, eterm, runs,
    ...(tid==='pca' ? {n_clusters: (TOOL_OPTS.pca.n_clusters ? TOOL_OPTS.pca.n_clusters() : 3)} : {}),
    ...(tid==='fel' ? {target_pc1: TOOL_OPTS.fel.target_pc1(), target_pc2: TOOL_OPTS.fel.target_pc2()} : {}),
    ...((_cc && _cc.cmd)   ? {custom_cmd:   _cc.cmd}   : {}),
    ...((_cc && _cc.stdin !== undefined) ? {custom_stdin: _cc.stdin} : {}),
  }
  const res  = await fetch('/api/run-analysis',{method:'POST',
    headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)})
  const {job_id, error} = await res.json()
  if (error) {
    document.getElementById('an-console').innerHTML = `<span class="err">[ERROR] ${error}</span>`
    resetAnBtn(); return
  }
  _anJob = job_id
  _anTimer = {h:null}
  poll(job_id, {
    conEl: document.getElementById('an-console'),
    timerRef: _anTimer,
    onDone: d => {
      resetAnBtn()
      document.getElementById('an-stop-btn').style.display = 'none'
      if (d.status==='done' && d.result) {
        document.getElementById('an-status').textContent = '✓ Done!'
        document.getElementById('tool-'+tid).classList.add('done')
        if (d.result.sys_stab || d.result.equil_all) {
          const _title = d.result.equil_all ? 'Equilibration' : 'System Stability'
          _toolResults[tid] = {result: d.result, renderer: r => renderSysStab(r, _title)}
          renderSysStab(d.result, _title)
        } else {
          _toolResults[tid] = {result: d.result, renderer: renderResults}
          renderResults(d.result)
        }
      } else {
        document.getElementById('an-status').textContent = '✗ Failed'
      }
    }
  })
}

function resetAnBtn() {
  document.getElementById('an-run-btn').disabled = false
  document.getElementById('an-spin').style.display = 'none'
}

// ── ProLIF ──
async function runProlif() {
  const traj   = document.getElementById('an-traj').value.trim()
  const tpr    = document.getElementById('an-tpr').value.trim()
  const outdir = document.getElementById('an-outdir').value.trim() || 'analysis_output'
  const lig    = document.getElementById('plf-lig').value.trim()
  const resid  = document.getElementById('plf-resid').value.trim()
  const cutoff = parseFloat(document.getElementById('plf-cutoff').value) || 30
  const step   = parseInt(document.getElementById('plf-step').value) || 2
  const radius = parseFloat(document.getElementById('plf-radius').value) || 20

  if (!traj || !tpr) { alert('Set trajectory and TPR paths first.'); return }
  if (!lig && !resid) { alert('Enter ligand resname or resid.'); return }

  document.getElementById('an-stop-btn').style.display = ''
  document.getElementById('an-output').style.display = ''
  document.getElementById('an-console').innerHTML = ''
  document.getElementById('an-status').textContent = 'Running ProLIF…'
  document.getElementById('an-prolif-run-btn').disabled = true
  document.getElementById('graphs-area').style.display = 'none'

  const res = await fetch('/api/run-prolif', {method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({traj, tpr, outdir, lig, resid, cutoff: cutoff/100, step, radius})})
  const {job_id, error} = await res.json()
  if (error) {
    document.getElementById('an-console').innerHTML = `<span class="err">[ERROR] ${error}</span>`
    document.getElementById('an-prolif-run-btn').disabled = false; return
  }
  _anJob = job_id; _anTimer = {h:null}
  poll(job_id, {
    conEl: document.getElementById('an-console'),
    timerRef: _anTimer,
    onDone: d => {
      document.getElementById('an-prolif-run-btn').disabled = false
      document.getElementById('an-stop-btn').style.display = 'none'
      if (d.status==='done' && d.result) {
        document.getElementById('an-status').textContent = '✓ Done!'
        document.getElementById('tool-prolif').classList.add('done')
        _toolResults['prolif'] = {result: d.result, renderer: renderProlifResult}
        renderProlifResult(d.result)
      } else {
        resetAnBtn()
        document.getElementById('an-status').textContent = '✗ Failed'
      }
    }
  })
}

function renderProlifResult(result) {
  const area = document.getElementById('graphs-area')
  const grid = document.getElementById('graph-grid')
  area.style.display = ''
  grid.innerHTML = ''
  document.getElementById('graphs-title').textContent = 'ProLIF — Protein-Ligand Interactions'

  const interactions = result.interactions || []
  if (!interactions.length) {
    grid.innerHTML = '<div class="graph-card" style="grid-column:1/-1"><p style="color:var(--text-sm);padding:16px">No interactions above cutoff.</p></div>'
    return
  }

  const card = document.createElement('div')
  card.className = 'graph-card single'
  card.style.gridColumn = '1/-1'

  const cols = ['Residue', 'Interaction', 'Occupancy (%)']
  const colWidths = ['160px','200px','130px']
  let html = `<p style="font-size:.72rem;color:var(--text-xs);margin-bottom:8px">
    Saved: <code>${result.csv_path||''}</code>${result.barcode_path ? ' &nbsp;|&nbsp; Barcode: <code>'+result.barcode_path+'</code>' : ''}</p>`
  html += `<table style="width:100%;border-collapse:collapse;font-size:.74rem">`
  html += `<tr style="background:var(--bg)">`
  cols.forEach((c,i)=>{ html += `<th style="padding:5px 10px;text-align:left;width:${colWidths[i]};border-bottom:2px solid var(--border);color:var(--text-sm)">${c}</th>` })
  html += `</tr>`
  interactions.forEach(([res, itype, occ]) => {
    const pct = (occ*100).toFixed(1)
    const clr = occ>=0.6 ? '#16a34a' : occ>=0.3 ? '#d97706' : '#6b7280'
    html += `<tr style="border-bottom:1px solid var(--border)">
      <td style="padding:4px 10px;font-family:var(--mono);font-size:.73rem">${res}</td>
      <td style="padding:4px 10px;color:${clr};font-weight:600">${itype}</td>
      <td style="padding:4px 10px">
        <div style="display:flex;align-items:center;gap:6px">
          <div style="flex:1;height:8px;background:var(--border);border-radius:4px">
            <div style="width:${pct}%;height:100%;background:${clr};border-radius:4px"></div>
          </div>
          <span style="min-width:40px;color:${clr};font-weight:600">${pct}%</span>
        </div>
      </td>
    </tr>`
  })
  html += `</table>`
  card.innerHTML = html
  grid.appendChild(card)
}

// ── Single Residue Interactions ──
async function runSingleRes() {
  const pdb    = document.getElementById('sr-pdb').value.trim()
  const resid  = parseInt(document.getElementById('sr-resid').value)
  const cutoff = parseFloat(document.getElementById('sr-cutoff').value) || 5.0
  const outdir = document.getElementById('an-outdir').value.trim() || 'analysis_output'

  if (!pdb) { alert('Enter a PDB file path.'); return }
  if (!resid || isNaN(resid)) { alert('Enter a valid residue ID number.'); return }

  document.getElementById('an-stop-btn').style.display = ''
  document.getElementById('an-output').style.display = ''
  document.getElementById('an-console').innerHTML = ''
  document.getElementById('an-status').textContent = `Searching interactions for residue ${resid}…`
  document.getElementById('an-sr-run-btn').disabled = true
  document.getElementById('graphs-area').style.display = 'none'

  const res = await fetch('/api/run-single-res', {method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({pdb, resid, cutoff, outdir})})
  const {job_id, error} = await res.json()
  if (error) {
    document.getElementById('an-console').innerHTML = `<span class="err">[ERROR] ${error}</span>`
    document.getElementById('an-sr-run-btn').disabled = false; return
  }
  _anJob = job_id; _anTimer = {h:null}
  poll(job_id, {
    conEl: document.getElementById('an-console'),
    timerRef: _anTimer,
    onDone: d => {
      document.getElementById('an-sr-run-btn').disabled = false
      document.getElementById('an-stop-btn').style.display = 'none'
      if (d.status==='done' && d.result) {
        document.getElementById('an-status').textContent = '✓ Done!'
        document.getElementById('tool-single_res').classList.add('done')
        _toolResults['single_res'] = {result: d.result, renderer: renderSingleResResult}
        renderSingleResResult(d.result)
      } else {
        resetAnBtn()
        document.getElementById('an-status').textContent = '✗ Failed'
      }
    }
  })
}

function renderSingleResResult(result) {
  const area = document.getElementById('graphs-area')
  const grid = document.getElementById('graph-grid')
  area.style.display = ''
  grid.innerHTML = ''
  document.getElementById('graphs-title').textContent =
    `Single Residue Interactions — Residue ${result.resid}`

  const rows = result.interactions || []
  const card = document.createElement('div')
  card.className = 'graph-card'
  card.style.gridColumn = '1/-1'

  const colourMap = {
    'H-bond / Salt bridge': '#16a34a',
    'Hydrophobic / vdW':    '#d97706',
    'Weak contact':         '#6b7280'
  }
  let html = `<p style="font-size:.72rem;color:var(--text-xs);margin-bottom:8px">
    Saved: <code>${result.out_path||''}</code> &nbsp;|&nbsp;
    ${rows.length} interactions within ${result.cutoff}Å
    <span style="margin-left:12px">
      <span style="color:#16a34a">●</span> H-bond/Salt bridge &lt;3.5Å &nbsp;
      <span style="color:#d97706">●</span> Hydrophobic/vdW &lt;4.5Å &nbsp;
      <span style="color:#6b7280">●</span> Weak contact
    </span></p>`

  if (!rows.length) {
    html += '<p style="color:var(--text-sm);padding:12px 0">No interactions found in cutoff range.</p>'
  } else {
    html += `<table style="width:100%;border-collapse:collapse;font-size:.74rem">
      <tr style="background:var(--bg)">
        <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Residue</th>
        <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">ResID</th>
        <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Distance</th>
        <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Interaction Type</th>
      </tr>`
    rows.forEach(([rn, rid, dist, itype]) => {
      const clr = colourMap[itype] || '#374151'
      html += `<tr style="border-bottom:1px solid var(--border)">
        <td style="padding:4px 10px;font-family:var(--mono);font-weight:600">${rn}</td>
        <td style="padding:4px 10px;font-family:var(--mono)">${rid}</td>
        <td style="padding:4px 10px;font-family:var(--mono)">${dist.toFixed(2)} Å</td>
        <td style="padding:4px 10px;color:${clr};font-weight:600">${itype}</td>
      </tr>`
    })
    html += '</table>'
  }
  card.innerHTML = html
  grid.appendChild(card)
}

// ── Charts ──
const PAL = ['#7c3aed','#dc2626','#059669','#d97706','#0891b2','#be185d','#4338ca']

function renderSysStab(result, title='System Stability') {
  const area = document.getElementById('graphs-area')
  const grid = document.getElementById('graph-grid')
  area.style.display = ''
  grid.innerHTML = ''
  
  // Clear any previous tables
  let tableContainer = document.getElementById('stab-table-container')
  if (tableContainer) tableContainer.remove()
  
  Object.values(_charts).forEach(ch => { try{ch.destroy()}catch(e){} })
  _charts = {}
  document.getElementById('graphs-title').textContent = title
  grid.className = 'graph-grid'

  const panels = result.panels || []
  panels.forEach((p, i) => {
    const card = document.createElement('div')
    card.className = 'graph-card'
    card.style.gridColumn = '1 / -1'
    if (p.error) {
      card.innerHTML = `<h4>${p.term}</h4><p style="color:var(--red);font-size:.78rem;padding:8px">${p.error}</p>`
    } else {
      const h = (p.term||'').toLowerCase().includes('rmsf') ? 380 : 340
      card.innerHTML = `<h4>${p.term}</h4><div style="position:relative;height:${h}px"><canvas id="stab-chart-${i}" style="width:100%;height:100%"></canvas></div>`
    }
    grid.appendChild(card)
    if (!p.error) setTimeout(() => drawChart('stab-chart-'+i, p, i), 60+i*40)
  })
  
  if (result.table && result.table.length > 0) {
    const tableDiv = document.createElement('div')
    tableDiv.id = 'stab-table-container'
    tableDiv.style.marginTop = '30px'
    let tableHTML = '<table style="width:100%;border-collapse:collapse;background:#1a2332;border:1px solid #2a3f5f">'
    tableHTML += '<thead style="background:#0f1419"><tr style="border-bottom:1px solid #2a3f5f"><th style="padding:10px;text-align:left;color:#aaa;font-weight:600">Property</th><th style="padding:10px;text-align:right;color:#aaa;font-weight:600">Last Value</th><th style="padding:10px;text-align:right;color:#aaa;font-weight:600">Average</th></tr></thead>'
    tableHTML += '<tbody>'
    result.table.forEach(row => {
      tableHTML += `<tr style="border-bottom:1px solid #2a3f5f"><td style="padding:10px;color:#e0e0e0;font-weight:500">${row[0]}</td><td style="padding:10px;text-align:right;color:#51cf66;font-weight:600">${row[1]}</td><td style="padding:10px;text-align:right;color:#51cf66;font-weight:600">${row[2]}</td></tr>`
    })
    tableHTML += '</tbody></table>'
    tableDiv.innerHTML = tableHTML
    area.appendChild(tableDiv)
  }
}

function renderResults(result) {
  const area = document.getElementById('graphs-area')
  const grid = document.getElementById('graph-grid')
  area.style.display = ''
  grid.innerHTML = ''
  
  // Clear any previous tables
  let tableContainer = document.getElementById('stab-table-container')
  if (tableContainer) tableContainer.remove()
  
  Object.values(_charts).forEach(c => { try{c.destroy()}catch(e){} })
  _charts = {}

  if (result.multi) {
    const rr = result.results || []
    document.getElementById('graphs-title').textContent =
      `${(result.tid||'').toUpperCase()} — ${rr.length} Run${rr.length!==1?'s':''} Comparison`
    grid.className = 'graph-grid' + (rr.length===1?' single':'')
    rr.forEach((r,i) => {
      const card = document.createElement('div')
      card.className = 'graph-card'
      card.style.gridColumn = '1 / -1'
      card.innerHTML = `<h4>Run ${r.run_idx}${r.outdir?' — '+r.outdir:''}</h4>
        <div style="position:relative;height:400px"><canvas id="chart-${i}" style="width:100%;height:100%"></canvas></div>`
      grid.appendChild(card)
      setTimeout(() => drawChart('chart-'+i, r, i), 60)
    })
    document.getElementById('dl-btn').style.display = 'none'
  } else {
    document.getElementById('graphs-title').textContent = result.title || result.ylabel || 'Analysis'
    grid.className = 'graph-grid single'
    const card = document.createElement('div')
    card.className = 'graph-card'
    card.style.gridColumn = '1 / -1'
    card.innerHTML = `<div style="position:relative;height:460px"><canvas id="chart-single" style="width:100%;height:100%"></canvas></div>`
    grid.appendChild(card)
    if (result.tid === 'dssp') {
      card.querySelector('div').style.height = '500px'
      setTimeout(() => drawDsspChart('chart-single', result), 60)
      if (result.plot_png) {
        const imgCard = document.createElement('div')
        imgCard.className = 'graph-card'
        imgCard.style.cssText = 'margin-top:10px;grid-column:1/-1'
        imgCard.innerHTML =
          `<div class="card-title"><span class="dot"></span>Stacked Area Plot (matplotlib · 150 dpi)</div>` +
          `<img src="/api/image?path=${encodeURIComponent(result.plot_png)}"` +
          ` style="width:100%;border-radius:8px;border:1px solid var(--border);display:block" alt="DSSP stacked"/>` +
          `<a href="/api/download?path=${encodeURIComponent(result.plot_png)}"` +
          ` style="display:inline-flex;align-items:center;gap:5px;margin-top:8px;font-size:.74rem;` +
          `color:var(--accent);font-weight:600;text-decoration:none">⬇ Download PNG</a>`
        grid.appendChild(imgCard)
        grid.className = 'graph-grid single'
      }
    } else if (result.pca_clusters) {
      card.querySelector('div').style.height = '520px'
      setTimeout(() => drawPcaClusterChart('chart-single', result), 60)
      if (result.plot_png) {
        const pcaImgCard = document.createElement('div')
        pcaImgCard.className = 'graph-card'
        pcaImgCard.style.cssText = 'margin-top:10px;grid-column:1/-1'
        pcaImgCard.innerHTML =
          `<div class="card-title"><span class="dot"></span>PCA Scatter · matplotlib · 150 dpi (generated by PCA.py)</div>` +
          `<img src="/api/image?path=${encodeURIComponent(result.plot_png)}"` +
          ` style="width:100%;border-radius:8px;border:1px solid var(--border);display:block" alt="PCA scatter"/>` +
          `<a href="/api/download?path=${encodeURIComponent(result.plot_png)}"` +
          ` style="display:inline-flex;align-items:center;gap:5px;margin-top:8px;font-size:.74rem;` +
          `color:var(--accent);font-weight:600;text-decoration:none">⬇ Download PNG</a>`
        grid.appendChild(pcaImgCard)
        grid.className = 'graph-grid single'
      }
    } else if (result.fel_result) {
      // FEL: show only the matplotlib PNG (no Chart.js canvas needed)
      card.innerHTML = ''   // remove the empty canvas placeholder
      if (result.plot_png) {
        card.innerHTML =
          `<div class="card-title"><span class="dot"></span>Free Energy Landscape · 300 dpi (generated by FEL.py)</div>` +
          `<img src="/api/image?path=${encodeURIComponent(result.plot_png)}"` +
          ` style="width:100%;border-radius:8px;border:1px solid var(--border);display:block" alt="FEL"/>` +
          `<a href="/api/download?path=${encodeURIComponent(result.plot_png)}"` +
          ` style="display:inline-flex;align-items:center;gap:5px;margin-top:8px;font-size:.74rem;` +
          `color:var(--accent);font-weight:600;text-decoration:none">⬇ Download PNG</a>`
      }
      // Minimum-frame info box
      if (result.frame_idx != null) {
        const minCard = document.createElement('div')
        minCard.className = 'graph-card'
        minCard.style.cssText = 'margin-top:10px;font-size:.78rem;line-height:1.7;grid-column:1/-1'
        minCard.innerHTML =
          `<div class="card-title"><span class="dot"></span>Minimum Frame Report</div>` +
          `<table style="width:100%;border-collapse:collapse">` +
          `<tr><td style="color:var(--text-sm);padding:2px 8px 2px 0">FEL minimum (KDE grid)</td>` +
          `    <td><b>PC1 = ${result.fel_min_pc1?.toFixed(4)}  &nbsp; PC2 = ${result.fel_min_pc2?.toFixed(4)}</b></td></tr>` +
          `<tr><td style="color:var(--text-sm);padding:2px 8px 2px 0">Closest frame index</td>` +
          `    <td><b># ${result.frame_idx}</b></td></tr>` +
          `<tr><td style="color:var(--text-sm);padding:2px 8px 2px 0">Frame coordinates</td>` +
          `    <td>PC1 = ${result.frame_pc1?.toFixed(4)}  &nbsp; PC2 = ${result.frame_pc2?.toFixed(4)}</td></tr>` +
          `<tr><td style="color:var(--text-sm);padding:2px 8px 2px 0">Total frames</td>` +
          `    <td>${result.n_frames}</td></tr>` +
          `</table>` +
          (result.txt_path
            ? `<a href="/api/download?path=${encodeURIComponent(result.txt_path)}"` +
              ` style="display:inline-flex;align-items:center;gap:5px;margin-top:8px;font-size:.74rem;` +
              `color:var(--accent);font-weight:600;text-decoration:none">⬇ Download report TXT</a>`
            : '')
        grid.appendChild(minCard)
      }
      grid.className = 'graph-grid single'
    } else {
      setTimeout(() => drawChart('chart-single', result, 0), 60)
    }
    _lastXvg = result.xvg_path
    if (_lastXvg) {
      document.getElementById('dl-btn').style.display = ''
      document.getElementById('dl-path').textContent = _lastXvg
    }
  }
}

function drawChart(canvasId, result, offset) {
  const {title, xlabel, ylabel, ylabels, data} = result
  const ctx = document.getElementById(canvasId)
  if (!ctx) return
  if (!data || data.length < 2) {
    ctx.style.display = 'none'
    ctx.insertAdjacentHTML('afterend', '<p style="color:var(--red);font-size:.8rem;padding:10px">No plottable data — XVG may be empty or unreadable. Check the console log.</p>')
    return
  }
  const xData = data[0]
  const datasets = []
  for (let i = 1; i < data.length; i++) {
    datasets.push({
      label: ylabels && ylabels[i-1] ? ylabels[i-1] : `Series ${i}`,
      data: data[i].map((y,j) => ({x:xData[j], y})),
      borderColor: PAL[(offset+i-1) % PAL.length],
      backgroundColor: 'transparent',
      borderWidth: 1.6, pointRadius: 0, tension: 0.2,
    })
  }
  const inst = new Chart(ctx.getContext('2d'), {
    type: 'line', data: {datasets},
    options: {
      responsive:true, maintainAspectRatio:false, animation:{duration:300},
      plugins: {
        title:{display:!!title, text:title, color:'#5b21b6', font:{size:13,weight:'bold'}},
        legend:{labels:{color:'#4a3070', font:{size:11}, boxWidth:14}},
        tooltip:{mode:'index', intersect:false},
      },
      scales: {
        x:{type:'linear', title:{display:true,text:xlabel||'X',color:'#7c5ea8',font:{size:11}},
           grid:{color:'#ece6f8'}, ticks:{color:'#7c5ea8',maxTicksLimit:8,font:{size:10}}},
        y:{title:{display:true,text:ylabel||'Y',color:'#7c5ea8',font:{size:11}},
           grid:{color:'#ece6f8'}, ticks:{color:'#7c5ea8',font:{size:10}}},
      },
    }
  })
  _charts[canvasId] = inst
}

function drawDsspChart(canvasId, result) {
  const {xlabel, ylabels, data} = result
  const ctx = document.getElementById(canvasId)
  if (!ctx || !data || data.length < 2) return
  const xData = data[0]
  // Coil=grey, Turns=amber, Sheets=blue, Helices=purple
  const DSSP_COLORS = {
    'Coil':    {border:'#9ca3af', bg:'rgba(156,163,175,0.45)'},
    'Turns':   {border:'#d97706', bg:'rgba(217,119,6,0.45)'},
    'Sheets':  {border:'#2563eb', bg:'rgba(37,99,235,0.45)'},
    'Helices': {border:'#7c3aed', bg:'rgba(124,58,237,0.45)'},
  }
  const datasets = ylabels.map((lbl, i) => {
    const c = DSSP_COLORS[lbl] || {border: '#888', bg: 'rgba(128,128,128,0.3)'}
    return {
      label: lbl,
      data:  (data[i+1]||[]).map((y,j) => ({x: xData[j], y})),
      borderColor: c.border, backgroundColor: c.bg,
      borderWidth: 1.8, pointRadius: 0, tension: 0.25, fill: true,
    }
  })
  const inst = new Chart(ctx.getContext('2d'), {
    type: 'line', data: {datasets},
    options: {
      responsive: true, maintainAspectRatio: false, animation: {duration: 300},
      plugins: {
        title:   {display: true, text: 'Secondary Structure over Time', color: '#5b21b6', font: {size: 13, weight: 'bold'}},
        legend:  {labels: {color: '#4a3070', font: {size: 11}, boxWidth: 14}},
        tooltip: {mode: 'index', intersect: false,
          callbacks: {label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}%`}},
      },
      scales: {
        x: {type:'linear', title:{display:true, text: xlabel||'Time (ps)', color:'#7c5ea8', font:{size:11}},
            stacked: false, grid:{color:'#ece6f8'}, ticks:{color:'#7c5ea8', maxTicksLimit:8, font:{size:10}}},
        y: {min:0, max:100, title:{display:true, text:'Secondary Structure (%)', color:'#7c5ea8', font:{size:11}},
            grid:{color:'#ece6f8'}, ticks:{color:'#7c5ea8', font:{size:10}, callback: v => v+'%'}},
      },
    }
  })
  _charts[canvasId] = inst
}

function drawPcaClusterChart(canvasId, result) {
  const {pc1, pc2, labels, centers, n_clusters, explained, n_frames} = result
  const ctx = document.getElementById(canvasId)
  if (!ctx || !pc1 || !pc2 || !labels) return
  const CPALS = [
    {border:'#7c3aed', bg:'rgba(124,58,237,0.50)'},
    {border:'#059669', bg:'rgba(5,150,105,0.50)'},
    {border:'#d97706', bg:'rgba(217,119,6,0.50)'},
    {border:'#dc2626', bg:'rgba(220,38,38,0.50)'},
    {border:'#2563eb', bg:'rgba(37,99,235,0.50)'},
    {border:'#0891b2', bg:'rgba(8,145,178,0.50)'},
    {border:'#be185d', bg:'rgba(190,24,93,0.50)'},
    {border:'#65a30d', bg:'rgba(101,163,13,0.50)'},
  ]
  // Group frames by cluster
  const clusterPts = {}
  for (let i = 0; i < pc1.length; i++) {
    const k = labels[i]
    if (!clusterPts[k]) clusterPts[k] = []
    clusterPts[k].push({x: pc1[i], y: pc2[i]})
  }
  const datasets = Object.entries(clusterPts)
    .sort((a,b) => parseInt(a[0])-parseInt(b[0]))
    .map(([k, pts]) => {
      const ki = parseInt(k)
      const c  = CPALS[ki % CPALS.length]
      const pct = (pts.length / n_frames * 100).toFixed(1)
      return {
        label: `State ${ki+1}  (${pct}%,  n=${pts.length})`,
        data: pts,
        borderColor: c.border, backgroundColor: c.bg,
        pointRadius: 2.5, pointHoverRadius: 5, borderWidth: 0.5,
      }
    })
  // Cluster centres as star markers
  if (centers && centers.length) {
    datasets.push({
      label: 'Centroids',
      data: centers.map(c => ({x: c[0], y: c[1]})),
      borderColor: '#1a0a3a', backgroundColor: '#fff',
      pointRadius: 9, pointStyle: 'star',
      borderWidth: 2.5, pointHoverRadius: 11,
    })
  }
  const xLbl = explained && explained[0] != null ? `PC1 (${explained[0]}% var)` : 'PC1 (nm)'
  const yLbl = explained && explained[1] != null ? `PC2 (${explained[1]}% var)` : 'PC2 (nm)'
  const inst = new Chart(ctx.getContext('2d'), {
    type: 'scatter',
    data: {datasets},
    options: {
      responsive: true, maintainAspectRatio: false, animation: {duration: 250},
      plugins: {
        title: {display: true,
          text: `PCA Conformational States  ·  k=${n_clusters} clusters  ·  ${n_frames} frames`,
          color: '#5b21b6', font: {size: 13, weight: 'bold'}},
        legend: {labels: {color: '#4a3070', font: {size: 11}, boxWidth: 12}},
        tooltip: {callbacks: {
          label: c => c.dataset.label.startsWith('Centroid')
            ? `Centroid: PC1=${c.parsed.x.toFixed(3)}, PC2=${c.parsed.y.toFixed(3)}`
            : `PC1=${c.parsed.x.toFixed(3)}, PC2=${c.parsed.y.toFixed(3)}`
        }},
      },
      scales: {
        x: {title:{display:true,text:xLbl,color:'#7c5ea8',font:{size:11}},
            grid:{color:'#ece6f8'}, ticks:{color:'#7c5ea8',font:{size:10}}},
        y: {title:{display:true,text:yLbl,color:'#7c5ea8',font:{size:11}},
            grid:{color:'#ece6f8'}, ticks:{color:'#7c5ea8',font:{size:10}}},
      }
    }
  })
  _charts[canvasId] = inst
}

async function dlXvg() {
  if (!_lastXvg) return
  const r = await fetch('/api/download?path='+encodeURIComponent(_lastXvg))
  const blob = await r.blob()
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = _lastXvg.split('/').pop()
  a.click()
}

// ── RMSF Debug ──
async function runRmsfDebug() {
  const tpr    = document.getElementById('an-tpr').value.trim()
  const traj   = document.getElementById('an-traj').value.trim()
  const outdir = document.getElementById('an-outdir').value.trim() || 'analysis_output'
  const grp    = document.getElementById('rmsf-grp').value
  if (!tpr)  { alert('Set the TPR file path first.'); return }
  if (!traj) { alert('Set the trajectory file path first.'); return }

  const panel  = document.getElementById('dbg-rmsf-panel')
  const status = document.getElementById('dbg-rmsf-status')
  const btn    = document.getElementById('dbg-rmsf-btn')
  panel.classList.add('open')
  btn.disabled = true
  status.textContent = '⟳ Running…'
  document.getElementById('dbg-groups-list').innerHTML = '<span style="font-size:.7rem;color:var(--text-xs)">detecting…</span>'
  document.getElementById('dbg-gmx-out').textContent = '—'
  document.getElementById('dbg-result-box').innerHTML = ''

  try {
    const res = await fetch('/api/debug-rmsf', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({tpr, traj, outdir, grp})
    })
    const d = await res.json()

    // ── Groups ──
    const grpList = document.getElementById('dbg-groups-list')
    grpList.innerHTML = ''
    const normSel = grp.toLowerCase().replace(/ /g,'-')
    ;(d.groups || []).forEach(g => {
      const chip = document.createElement('span')
      chip.className = 'dbg-grp-chip'
      chip.textContent = `${g.idx}: ${g.name}`
      // Highlight: exact match (green) or close match (amber)
      const gLow = g.name.toLowerCase().replace(/ /g,'-')
      if (gLow === normSel || g.name === grp)          chip.classList.add('match')
      else if (gLow.includes(normSel) || normSel.includes(gLow)) chip.classList.add('near')
      chip.title = 'Click to use this group'
      chip.onclick = () => {
        document.getElementById('rmsf-grp').value = g.name
        // Add as a new option if not already present
        const sel = document.getElementById('rmsf-grp')
        if (![...sel.options].some(o => o.value === g.name)) {
          const opt = document.createElement('option')
          opt.value = opt.textContent = g.name
          sel.appendChild(opt)
          sel.value = g.name
        }
      }
      grpList.appendChild(chip)
    })
    if (!(d.groups || []).length) {
      grpList.innerHTML = '<span style="color:var(--red);font-size:.7rem">Could not read groups from TPR</span>'
    }

    // ── Command ──
    document.getElementById('dbg-cmd-shown').textContent  = d.cmd   || '—'
    document.getElementById('dbg-stdin-shown').textContent = d.stdin ? d.stdin.replace(/\\n/g,' ↵ ') : '—'

    // ── Full output ──
    const outEl = document.getElementById('dbg-gmx-out')
    outEl.innerHTML = ''
    ;(d.output || '').split('\n').forEach(line => {
      const span = document.createElement('span')
      span.className = /error|fatal|fatal error/i.test(line) ? 'dbg-err'
                     : /warning/i.test(line)                 ? 'dbg-warn'
                     : /^\s*[0-9]+\s+\w/i.test(line)        ? 'dbg-ok'   // group list lines
                     : ''
      span.textContent = line + '\n'
      outEl.appendChild(span)
    })
    outEl.scrollTop = outEl.scrollHeight

    // ── Result box ──
    const rb = document.getElementById('dbg-result-box')
    if (d.success) {
      rb.innerHTML = `<div class="dbg-result ok">✓ XVG created successfully — RMSF should work</div>`
      status.textContent = '✓ Done'
    } else {
      rb.innerHTML = `<div class="dbg-result fail">✗ Failed: ${(d.error||'see output above').replace(/</g,'&lt;')}</div>`
      status.textContent = '✗ Failed'
    }
  } catch(e) {
    status.textContent = '✗ Error'
    document.getElementById('dbg-result-box').innerHTML =
      `<div class="dbg-result fail">✗ Request failed: ${e.message}</div>`
  } finally {
    btn.disabled = false
  }
}

// ── GMX Version ──
async function fetchGmxVersion() {
  try {
    const r = await fetch('/api/gmx-version', {method:'POST'})
    const d = await r.json()
    const el = document.getElementById('gmx-ver-badge')
    if (d.version) {
      el.textContent = `GROMACS ${d.version}`
      el.style.background = '#ecfdf5'; el.style.color = 'var(--green)'
    } else {
      el.textContent = 'GROMACS not detected'
      el.style.background = 'var(--red-lt)'; el.style.color = 'var(--red)'
    }
  } catch(e) {
    document.getElementById('gmx-ver-badge').textContent = 'GROMACS ?'
  }
}
fetchGmxVersion()

// ── Accordion ──
function toggleAcc(hdr) {
  const body = hdr.nextElementSibling
  const arrow = hdr.querySelector('.acc-arrow')
  if (!body) return
  const collapsed = body.classList.toggle('collapsed')
  if (arrow) arrow.style.transform = collapsed ? 'rotate(-90deg)' : ''
}
// Auto-init accordions on all cards in Pipeline and Analysis panes
function initAccordions() {
  document.querySelectorAll('#pane-pipeline .card, #pane-analysis .card').forEach(card => {
    const title = card.querySelector('.card-title')
    if (!title || title.parentElement.classList.contains('acc-hdr')) return
    // Wrap title in acc-hdr
    const hdr = document.createElement('div')
    hdr.className = 'acc-hdr'
    hdr.onclick = () => toggleAcc(hdr)
    const arrow = document.createElement('span')
    arrow.className = 'acc-arrow'; arrow.textContent = '▼'
    title.style.marginBottom = '0'
    card.insertBefore(hdr, title)
    hdr.appendChild(title)
    hdr.appendChild(arrow)
    // Wrap remaining children in acc-body
    const body = document.createElement('div')
    body.className = 'acc-body'
    while (card.childNodes.length > 1) body.appendChild(card.childNodes[1])
    card.appendChild(body)
  })
}
initAccordions()

// ── Shared: pickDirInto (pick dir and put value in element) ──
async function pickDirInto(id) {
  const r = await fetch('/api/pick-dir', {method:'POST'})
  const d = await r.json()
  if (d.path) document.getElementById(id).value = d.path
  return d.path || ''
}

// ══════════════════════════════════════
//  RUN HERE TAB
// ══════════════════════════════════════
let _rhGpu = false, _rhPbc = true, _rhJob = null, _rhTimer = null, _rhSims = [], _rhLogCursor = 0

function rhSetGpu(on) {
  _rhGpu = on
  document.getElementById('rh-gpu-btn').classList.toggle('active', on)
  document.getElementById('rh-cpu-btn').classList.toggle('active', !on)
  const wrap = document.getElementById('rh-gpu-id-wrap')
  if (wrap) wrap.style.display = on ? 'flex' : 'none'
}

function rhSetPbc(on) {
  _rhPbc = on
  document.getElementById('rh-pbc-yes').classList.toggle('active', on)
  document.getElementById('rh-pbc-no').classList.toggle('active', !on)
}

async function rhDetectCuda() {
  const box = document.getElementById('rh-cuda-info')
  box.style.display = ''; box.textContent = 'Detecting…'
  try {
    const r = await fetch('/api/gpu-info', {method:'POST'})
    const d = await r.json()
    let txt = d.cuda ? `CUDA ${d.cuda}  ` : 'No CUDA  '
    if (d.gpus && d.gpus.length) d.gpus.forEach(g => { txt += `GPU ${g.id}: ${g.name} (${g.vram_mb} MB)  ` })
    else txt += 'No NVIDIA GPU detected'
    box.textContent = txt
    if (d.auto_detected) rhSetGpu(true)
  } catch(e) { box.textContent = 'Detection failed' }
}

function rhUpdatePaths() {
  const main = document.getElementById('rh-main').value.trim() || '?'
  const out  = document.getElementById('rh-output-sub').value.trim()
  const outDesc = out ? `${main}/${out}/sim1/` : `${main}/sim1/ (in-place)`
  document.getElementById('rh-paths-preview').innerHTML =
    `📁 ${main}/  <span style="color:var(--text-xs)">← prepped subfolders here</span><br>` +
    `&nbsp;&nbsp;├─ sim1/ &nbsp;sim2/ &nbsp;… &nbsp;<span style="color:var(--text-xs)">(each has ionized.gro + topol.top)</span><br>` +
    `📂 Outputs → ${outDesc}`
}
rhUpdatePaths()

async function rhScanFolders() {
  const main = document.getElementById('rh-main').value.trim()
  const msg  = document.getElementById('rh-scan-msg')
  if (!main) { msg.textContent = 'Please set the folder first.'; return }
  msg.textContent = 'Scanning…'
  try {
    const r = await fetch('/api/scan-prepped', {method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify({dir: main})})
    const d = await r.json()
    if (d.error) { msg.textContent = d.error; return }
    _rhSims = d.sims || []
    const ready = _rhSims.filter(s => s.ready).length
    msg.textContent = `Found ${_rhSims.length} folder(s), ${ready} ready`
    rhBuildSimList()
    document.getElementById('rh-sims-card').style.display = ''
    document.getElementById('rh-settings-card').style.display = ''
    document.getElementById('rh-action-bar').style.display = ''
  } catch(e) { msg.textContent = 'Error: ' + e }
}

function rhBuildSimList() {
  const list = document.getElementById('rh-sim-list')
  list.innerHTML = ''
  const main = document.getElementById('rh-main').value.trim()
  const outSub = document.getElementById('rh-output-sub').value.trim()
  _rhSims.forEach((sim, i) => {
    const row = document.createElement('div')
    row.className = 'sim-row ' + (sim.ready ? 'has-pdb' : 'no-pdb')
    const outDir = outSub ? `${main}/${outSub}/${sim.name}/` : `${sim.path}/`
    const mdpStatus = sim.has_mdps && sim.has_mdps.length > 0
      ? `<span class="sim-pdb-tag">✓ ${sim.has_mdps.length} MDP</span>`
      : `<span class="sim-no-pdb">✗ no MDP</span>`
    const readyBadge = sim.ready
      ? `<span class="sim-pdb-tag">✓ ionized.gro + topol.top</span>`
      : `<span class="sim-no-pdb">✗ missing prep files</span>`
    row.innerHTML = `
      <input type="checkbox" id="rh-chk-${i}" ${sim.ready ? 'checked' : 'disabled'}>
      <span class="sim-name">${sim.name}</span>
      ${readyBadge}
      ${mdpStatus}
      <span style="font-size:.66rem;color:var(--text-xs);font-family:var(--mono);margin-left:4px">→ ${outDir}</span>`
    list.appendChild(row)
  })
  rhUpdateSelCount()
}

function rhSelectAll(v) {
  _rhSims.forEach((sim, i) => {
    const chk = document.getElementById(`rh-chk-${i}`)
    if (chk && !chk.disabled) chk.checked = v
  })
  rhUpdateSelCount()
}

function rhUpdateSelCount() {
  let n = 0
  _rhSims.forEach((_, i) => {
    const chk = document.getElementById(`rh-chk-${i}`)
    if (chk && chk.checked) n++
  })
  document.getElementById('rh-sel-count').textContent = `${n} selected`
}
document.addEventListener('change', e => {
  if (e.target && e.target.id && e.target.id.startsWith('rh-chk-')) rhUpdateSelCount()
})

function rhCollectCfg() {
  const gpuId = document.getElementById('rh-gpu-id')?.value?.trim() || '0'
  return {
    temperature: parseFloat(document.getElementById('rh-temp').value),
    em_steps:  parseInt(document.getElementById('rh-em-steps').value),
    nvt_steps: parseInt(document.getElementById('rh-nvt-steps').value),
    npt_steps: parseInt(document.getElementById('rh-npt-steps').value),
    md_steps:  parseInt(document.getElementById('rh-md-steps').value),
    use_gpu: _rhGpu, gpu_id: gpuId,
    do_pbc: _rhPbc, pressure: 1.0,
    ignored_errors: getIgnoredErrors('rh')
  }
}

async function rhRun() {
  const sims = []
  const main   = document.getElementById('rh-main').value.trim()
  const outSub = document.getElementById('rh-output-sub').value.trim()
  _rhSims.forEach((sim, i) => {
    const chk = document.getElementById(`rh-chk-${i}`)
    if (!chk || !chk.checked) return
    const outDir = outSub ? `${main}/${outSub}/${sim.name}` : sim.path
    sims.push({name: sim.name, src_dir: sim.path, outdir: outDir})
  })
  if (!sims.length) { document.getElementById('rh-run-status').textContent = 'No simulations selected.'; return }

  document.getElementById('rh-run-btn').disabled = true
  document.getElementById('rh-spin').style.display = ''
  document.getElementById('rh-stop-btn').style.display = ''
  document.getElementById('rh-output').style.display = ''
  document.getElementById('rh-console').innerHTML = ''
  _rhLogCursor = 0

  const cfg = rhCollectCfg()
  const res = await fetch('/api/run-here', {method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({sims, cfg})})
  const d = await res.json()
  if (d.error) { document.getElementById('rh-run-status').textContent = d.error; return }
  _rhJob = d.job_id
  _rhTimer = setInterval(() => rhPoll(), 1000)
}

async function rhPoll() {
  if (!_rhJob) return
  let d
  try { const r = await fetch('/api/status/' + _rhJob); d = await r.json() } catch(e) { return }
  const con = document.getElementById('rh-console')
  const newEntries = (d.log || []).slice(_rhLogCursor)
  newEntries.forEach(e => appendLog(con, e.tag, e.msg))
  _rhLogCursor += newEntries.length
  if (d.confirmation) await handleJobConfirmation(_rhJob, d, 'rh-run-status')
  if (d.status !== 'running') {
    clearInterval(_rhTimer); _rhJob = null; _rhLogCursor = 0
    document.getElementById('rh-spin').style.display = 'none'
    document.getElementById('rh-run-btn').disabled = false
    document.getElementById('rh-stop-btn').style.display = 'none'
    const errMsg = (d.log || []).filter(e => e.tag === 'error').map(e => e.msg).pop() || ''
    document.getElementById('rh-run-status').textContent =
      d.status === 'error' ? '✗ ' + errMsg : '✓ All simulations complete'
  }
}

async function rhStop() {
  if (_rhJob) await fetch('/api/stop/' + _rhJob, {method:'POST'})
  clearInterval(_rhTimer); _rhJob = null; _rhLogCursor = 0
  document.getElementById('rh-spin').style.display = 'none'
  document.getElementById('rh-run-btn').disabled = false
  document.getElementById('rh-stop-btn').style.display = 'none'
  document.getElementById('rh-run-status').textContent = '■ Stopped'
}

// ══════════════════════════════════════
//  PREP REMOTE TAB
// ══════════════════════════════════════
let _prJob = null, _prTimer = null, _prSims = [], _prLogCursor = 0

function prJoinPath(main, sub) {
  main = main.replace(/\/+$/, '')
  if (!sub) return main
  if (sub.startsWith('/')) return sub.replace(/\/+$/, '')
  return main + '/' + sub
}
function prUpdatePaths() {
  const main = document.getElementById('pr-main').value.trim() || '?'
  const inp  = document.getElementById('pr-input-sub').value.trim() || 'input'
  const out  = document.getElementById('pr-output-sub').value.trim() || 'prep_files'
  document.getElementById('pr-paths-preview').innerHTML =
    `📁 ${main}/<br>` +
    `&nbsp;&nbsp;├─ ${inp}/&nbsp;&nbsp;<span style="color:var(--text-xs)">← source docking folders</span><br>` +
    `&nbsp;&nbsp;│&nbsp;&nbsp;&nbsp;├─ sim1/ &nbsp;sim2/ &nbsp;…<br>` +
    `&nbsp;&nbsp;└─ ${out}/&nbsp;&nbsp;<span style="color:var(--text-xs)">← prep output (transfer this)</span><br>` +
    `&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├─ sim1/ &nbsp;sim2/ &nbsp;…`
}
prUpdatePaths()

async function prScanFolders() {
  const main = document.getElementById('pr-main').value.trim()
  const sub  = document.getElementById('pr-input-sub').value.trim()
  const msg  = document.getElementById('pr-scan-msg')
  if (!main) { msg.textContent = 'Please set the main folder first.'; return }
  const dir = sub ? main + '/' + sub : main
  msg.textContent = 'Scanning…'
  try {
    const r = await fetch('/api/scan-sims', {method:'POST',
      headers:{'Content-Type':'application/json'}, body: JSON.stringify({dir})})
    const d = await r.json()
    if (d.error) { msg.textContent = d.error; return }
    _prSims = d.sims || []
    msg.textContent = `Found ${_prSims.length} folder(s)`
    prBuildSimList()
    document.getElementById('pr-sims-card').style.display = ''
    document.getElementById('pr-settings-card').style.display = ''
    document.getElementById('pr-action-bar').style.display = ''
  } catch(e) { msg.textContent = 'Error: ' + e }
}

function prBuildSimList() {
  const list = document.getElementById('pr-sim-list')
  list.innerHTML = ''
  const out = prJoinPath(document.getElementById('pr-main').value.trim(),
                         document.getElementById('pr-output-sub').value.trim())
  _prSims.forEach((sim, i) => {
    const row = document.createElement('div')
    row.className = 'sim-row ' + (sim.has_pdb ? 'has-pdb' : 'no-pdb')
    const pdbLabel = sim.has_pdb
      ? `<span class="sim-pdb-tag">✓ ${sim.pdbs.length} PDB</span>`
      : `<span class="sim-no-pdb">✗ no PDB</span>`
    // Build ligand selector from detected HETATM residues
    const hetatm = sim.hetatm || []
    let ligSel = ''
    if (sim.has_pdb) {
      if (hetatm.length === 0) {
        ligSel = `<input type="text" id="pr-lig-${i}" placeholder="residue name"
          style="width:80px;font-size:.72rem;padding:2px 5px;text-transform:uppercase"
          title="No HETATM detected — enter ligand residue name manually"/>`
      } else {
        const opts = hetatm.map(r => `<option value="${r}">${r}</option>`).join('')
        ligSel = `<select id="pr-lig-${i}" style="font-size:.72rem;padding:2px 4px">
          ${opts}
          <option value="">— manual —</option>
        </select>`
      }
    }
    row.innerHTML = `
      <input type="checkbox" id="pr-chk-${i}" ${sim.has_pdb ? 'checked' : 'disabled'}>
      <span class="sim-name">${sim.name}</span>
      ${pdbLabel}
      ${ligSel ? `<label style="font-size:.7rem;color:var(--text-sm);margin:0 2px 0 6px">Lig:</label>${ligSel}` : ''}
      <span style="font-size:.68rem;color:var(--text-xs);font-family:var(--mono);margin-left:4px">→ ${out}/${sim.name}/</span>`
    list.appendChild(row)
  })
  prUpdateSelCount()
}

function prSelectAll(v) {
  _prSims.forEach((sim, i) => {
    const chk = document.getElementById(`pr-chk-${i}`)
    if (chk && !chk.disabled) chk.checked = v
  })
  prUpdateSelCount()
}

function prUpdateSelCount() {
  let n = 0
  _prSims.forEach((_, i) => {
    const chk = document.getElementById(`pr-chk-${i}`)
    if (chk && chk.checked) n++
  })
  document.getElementById('pr-sel-count').textContent = `${n} selected`
}
document.addEventListener('change', e => {
  if (e.target && e.target.id && e.target.id.startsWith('pr-chk-')) prUpdateSelCount()
})

let _prGpu = false
function prSetGpu(g) {
  _prGpu = g
  document.getElementById('pr-cpu-btn').classList.toggle('active', !g)
  document.getElementById('pr-gpu-btn').classList.toggle('active', g)
}
function prCollectCfg() {
  return {
    forcefield: document.getElementById('pr-ff').value,
    cgenff_mol2: document.getElementById('pr-cgenff-mol2').value.trim(),
    cgenff_str: document.getElementById('pr-cgenff-str').value.trim(),
    water: document.getElementById('pr-water').value,
    ph: parseFloat(document.getElementById('pr-ph').value),
    temperature: parseFloat(document.getElementById('pr-temp').value),
    em_steps:  parseInt(document.getElementById('pr-em-steps').value),
    nvt_steps: parseInt(document.getElementById('pr-nvt-steps').value),
    npt_steps: parseInt(document.getElementById('pr-npt-steps').value),
    md_steps:  parseInt(document.getElementById('pr-md-steps').value),
    ligand: document.getElementById('pr-ligand').value.trim().toUpperCase(),
    nc_lig: document.getElementById('pr-nc-lig').value,
    use_gpu: _prGpu, boxtype:'dodecahedron', boxdist:1.0, pressure:1.0,
    do_pbc: false, remove_water: true,
    outdir: prJoinPath(document.getElementById('pr-main').value.trim(),
                       document.getElementById('pr-output-sub').value.trim()),
    ignored_errors: getIgnoredErrors('pr')
  }
}

async function prRun() {
  const sims = []
  const outBase = prJoinPath(document.getElementById('pr-main').value.trim(),
                             document.getElementById('pr-output-sub').value.trim())
  _prSims.forEach((sim, i) => {
    const chk = document.getElementById(`pr-chk-${i}`)
    if (!chk || !chk.checked) return
    const ligEl = document.getElementById(`pr-lig-${i}`)
    const simLig = ligEl ? ligEl.value.trim().toUpperCase() : ''
    sims.push({name: sim.name, pdb: sim.pdbs[0] || '', outdir: outBase + '/' + sim.name, ligand: simLig})
  })
  if (!sims.length) { document.getElementById('pr-run-status').textContent = 'No simulations selected.'; return }

  document.getElementById('pr-run-btn').disabled = true
  document.getElementById('pr-spin').style.display = ''
  document.getElementById('pr-stop-btn').style.display = ''
  document.getElementById('pr-output').style.display = ''
  document.getElementById('pr-console').innerHTML = ''
  _prLogCursor = 0
  document.getElementById('pr-result-box').style.display = 'none'

  const cfg = prCollectCfg()
  const res = await fetch('/api/prep-files', {method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({sims, cfg})})
  const d = await res.json()
  if (d.error) { document.getElementById('pr-run-status').textContent = d.error; return }
  _prJob = d.job_id
  _prTimer = setInterval(() => prPoll(), 1000)
}

async function prPoll() {
  if (!_prJob) return
  let d
  try { const r = await fetch('/api/status/' + _prJob); d = await r.json() } catch(e) { return }
  const con = document.getElementById('pr-console')
  const newEntries = (d.log || []).slice(_prLogCursor)
  newEntries.forEach(e => appendLog(con, e.tag, e.msg))
  _prLogCursor += newEntries.length
  if (d.confirmation) await handleJobConfirmation(_prJob, d, 'pr-run-status')
  if (d.status !== 'running') {
    clearInterval(_prTimer); _prJob = null; _prLogCursor = 0
    document.getElementById('pr-spin').style.display = 'none'
    document.getElementById('pr-run-btn').disabled = false
    document.getElementById('pr-stop-btn').style.display = 'none'
    if (d.status !== 'error') {
      document.getElementById('pr-result-box').style.display = ''
      document.getElementById('pr-run-status').textContent = '✓ All prep complete'
    } else {
      const errMsg = (d.log || []).filter(e => e.tag === 'error').map(e => e.msg).pop() || ''
      document.getElementById('pr-run-status').textContent = '✗ ' + errMsg
    }
  }
}

async function prStop() {
  if (_prJob) await fetch('/api/stop/' + _prJob, {method:'POST'})
  clearInterval(_prTimer); _prJob = null; _prLogCursor = 0
  document.getElementById('pr-spin').style.display = 'none'
  document.getElementById('pr-run-btn').disabled = false
  document.getElementById('pr-stop-btn').style.display = 'none'
  document.getElementById('pr-run-status').textContent = '■ Stopped'
}

// ── Shared appendLog helper ──
function appendLog(con, tag, msg) {
  const colors = {
    ok:'var(--green)',error:'var(--red)',warn:'var(--amber)',
    header:'var(--accent)',cmd:'var(--text-md)',info:'var(--text-sm)',
    quote:'#7c3aed'
  }
  const line = document.createElement('div')
  line.style.color = colors[tag] || 'var(--text)'
  line.style.fontFamily = 'var(--mono)'
  line.style.fontSize = '.72rem'
  line.style.whiteSpace = 'pre-wrap'
  line.textContent = msg
  con.appendChild(line)
  con.scrollTop = con.scrollHeight
}

const GMX_ERROR_TYPES = [
  { id: "ff_mismatch", err: "Fatal force field mismatch", phase: "pdb2gmx", sev: "HIGH" },
  { id: "missing_h", err: "Missing hydrogen atoms / incomplete residues", phase: "pdb2gmx", sev: "HIGH" },
  { id: "non_standard_res", err: "Non-standard residues not in force field", phase: "pdb2gmx", sev: "HIGH" },
  { id: "clashing_solvation", err: "Clashing atoms after solvation (overlapping molecules)", phase: "solvate / genbox", sev: "HIGH" },
  { id: "not_neutral", err: "System not charge-neutral (net charge remains)", phase: "genion", sev: "HIGH" },
  { id: "em_failure", err: "Energy minimization failure (F_max never converges)", phase: "grompp / mdrun EM", sev: "HIGH" },
  { id: "small_box", err: "Incorrect periodic boundary conditions (box too small)", phase: "editconf", sev: "HIGH" },
  { id: "disulfide_missing", err: "Disulfide bonds missing from topology", phase: "pdb2gmx", sev: "HIGH" },
  { id: "wrong_protonation", err: "Wrong protonation state of titratable residues", phase: "pdb2gmx / structure prep", sev: "HIGH" },
  { id: "water_mismatch", err: "Water model mismatch", phase: "solvate", sev: "HIGH" },
  { id: "large_energy_em", err: "Large energy warnings at EM start (> 10⁶ kJ/mol)", phase: "mdrun EM", sev: "MEDIUM" },
  { id: "posre_missing", err: "Position restraint file missing or wrong atoms", phase: "grompp", sev: "MEDIUM" },
  { id: "insufficient_ions", err: "Insufficient ion concentration", phase: "genion", sev: "MEDIUM" },
  { id: "atom_count_mismatch", err: "Topology atom count mismatch with coordinate file", phase: "grompp", sev: "MEDIUM" },
  { id: "cutoff_mismatch", err: "Inconsistent cut-off / PME settings in .mdp", phase: "grompp", sev: "MEDIUM" },
  { id: "ligand_charges_missing", err: "Ligand partial charges not assigned (missing .itp)", phase: "pdb2gmx / topology", sev: "MEDIUM" },
  { id: "crystal_waters", err: "Crystal waters / heteroatoms not removed or parameterized", phase: "Structure cleaning", sev: "MEDIUM" },
  { id: "unusual_bonds", err: "Unusually bonded atoms warning (long bonds / bad angles)", phase: "pdb2gmx / grompp", sev: "MEDIUM" },
  { id: "chain_breaks", err: "Note: chain breaks detected", phase: "pdb2gmx", sev: "MEDIUM" },
  { id: "velocity_temp_mismatch", err: "Velocity generation with wrong temperature", phase: "grompp", sev: "MEDIUM" },
  { id: "duplicate_atoms", err: "Duplicate atom names in .pdb", phase: "pdb2gmx", sev: "LOW" },
  { id: "altloc_unresolved", err: "Alternative conformations (ALTLOC) not resolved", phase: "Structure cleaning", sev: "LOW" },
  { id: "asymmetric_box", err: "Slightly asymmetric simulation box", phase: "editconf", sev: "LOW" },
  { id: "remark_records", err: "REMARK / non-ATOM records not stripped", phase: "pdb2gmx", sev: "LOW" },
  { id: "unused_include", err: "Unused or unresolved include topology paths", phase: "grompp", sev: "LOW" },
  { id: "minor_bond_length", err: "Minor bond length warnings post-EM (< 5% deviation)", phase: "mdrun EM", sev: "LOW" }
];

function initErrorChecks(containerId, prefix) {
  const el = document.getElementById(containerId);
  if (!el) return;

  // Group by pipeline step (phase), preserving first-seen order
  const stepOrder = [];
  const byStep = {};
  GMX_ERROR_TYPES.forEach(item => {
    if (!byStep[item.phase]) { byStep[item.phase] = []; stepOrder.push(item.phase); }
    byStep[item.phase].push(item);
  });

  const SEV_COLOR = { HIGH: '#ef4444', MEDIUM: '#f59e0b', LOW: '#22c55e' };
  const SEV_LABEL = { HIGH: 'HIGH', MEDIUM: 'MED', LOW: 'LOW' };

  let html = `<div style="display:flex;flex-direction:column;gap:10px;font-size:12.5px;padding-top:10px;border-top:1px solid var(--border)">`;

  // Legend
  html += `<div style="display:flex;gap:12px;align-items:center;font-size:10.5px;color:var(--text-xs);margin-bottom:2px">
    <span style="font-weight:600;color:var(--text-sm)">Severity:</span>
    ${['HIGH','MEDIUM','LOW'].map(s =>
      `<span style="display:flex;align-items:center;gap:4px">
        <span style="width:8px;height:8px;border-radius:2px;background:${SEV_COLOR[s]};display:inline-block;flex-shrink:0"></span>
        ${SEV_LABEL[s]}
      </span>`
    ).join('')}
  </div>`;

  stepOrder.forEach(phase => {
    const items = byStep[phase];
    html += `<div style="background:var(--bg);border:1px solid var(--border);border-radius:7px;overflow:hidden">
      <div style="padding:5px 10px;background:var(--surface);border-bottom:1px solid var(--border);font-weight:600;font-size:11px;color:var(--text-sm);letter-spacing:.03em;text-transform:uppercase">
        ${phase}
      </div>
      <div style="padding:6px 8px;display:flex;flex-direction:column;gap:4px">`;

    items.forEach(item => {
      const checkboxId = `${prefix}-err-${item.id}`;
      const sevColor = SEV_COLOR[item.sev];
      html += `
        <label style="display:flex;align-items:flex-start;gap:8px;cursor:pointer;font-weight:normal;line-height:1.35;margin:0;user-select:none;padding:3px 4px;border-radius:4px;transition:background .12s" onmouseover="this.style.background='var(--bg)'" onmouseout="this.style.background='transparent'">
          <input type="checkbox" id="${checkboxId}" style="margin-top:3px;flex-shrink:0"/>
          <span style="width:4px;min-width:4px;align-self:stretch;background:${sevColor};border-radius:2px;margin-top:2px;flex-shrink:0;min-height:14px"></span>
          <span style="flex:1">
            <strong style="font-size:12px">${item.err}</strong>
          </span>
        </label>`;
    });

    html += `</div></div>`;
  });

  html += `</div>`;
  el.innerHTML = html;
}

function toggleErrorCard(containerId, btn) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const isHidden = el.style.display === 'none';
  el.style.display = isHidden ? 'block' : 'none';
  btn.textContent = isHidden ? 'Hide' : 'Show';
}

function getIgnoredErrors(prefix) {
  const ignored = [];
  GMX_ERROR_TYPES.forEach(item => {
    const chk = document.getElementById(`${prefix}-err-${item.id}`);
    if (chk && chk.checked) {
      ignored.push(item.id);
    }
  });
  return ignored;
}

// ── Auto Analysis ──
const AA_TOOLS = [
  {tid:'equil_all',  label:'Equilibration Overview (4-panel)'},
  {tid:'sys_stab',   label:'System Stability (4-panel)'},
  {tid:'rmsd',       label:'RMSD'},
  {tid:'rmsf',       label:'RMSF'},
  {tid:'rg',         label:'Radius of Gyration'},
  {tid:'hbond',      label:'H-Bonds'},
  {tid:'sasa',       label:'SASA'},
  {tid:'energy',     label:'Potential Energy'},
  {tid:'dist',       label:'Distance'},
  {tid:'dssp',       label:'DSSP (Secondary Structure)'},
  {tid:'pca',        label:'PCA Clustering'},
  {tid:'fel',        label:'Free Energy Landscape'},
  {tid:'prolif',     label:'ProLIF Interactions'},
  {tid:'single_res', label:'Single Residue Interactions'},
]

// State
let _aaStopped    = false
let _aaCurrentJid = null
let _aaResults    = {}   // tid → {result, error, label}

// ── Card toggle ──
function aaToggleCard(cb) {
  const card = cb.closest('.aa-check-card')
  const opts = card.querySelector('.aa-tool-opts')
  if (cb.checked) {
    card.classList.add('checked')
    if (opts) opts.style.display = ''
  } else {
    card.classList.remove('checked')
    if (opts) opts.style.display = 'none'
  }
}
function aaSelectAll() {
  document.querySelectorAll('#aa-check-grid input[type=checkbox]').forEach(cb => {
    cb.checked = true
    const card = cb.closest('.aa-check-card')
    card.classList.add('checked')
    const opts = card.querySelector('.aa-tool-opts')
    if (opts) opts.style.display = ''
  })
}
function aaDeselectAll() {
  document.querySelectorAll('#aa-check-grid input[type=checkbox]').forEach(cb => {
    cb.checked = false
    const card = cb.closest('.aa-check-card')
    card.classList.remove('checked')
    const opts = card.querySelector('.aa-tool-opts')
    if (opts) opts.style.display = 'none'
  })
}

// ── Detect ligand ──
async function aaDetectLigand() {
  const tpr = document.getElementById('aa-tpr').value.trim()
  const pdb = tpr.replace(/\.tpr$/i, '.pdb').replace(/md\.pdb$/, 'complex.pdb')
  const st  = document.getElementById('aa-ligand-status')
  if (!tpr) { st.textContent = 'Enter TPR path first'; return }
  st.textContent = 'Detecting…'
  try {
    const r = await fetch('/api/detect-hetatm', {method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify({pdb})})
    const d = await r.json()
    if (d.error) { st.textContent = d.error; return }
    // Populate the global reference selector
    const sel = document.getElementById('aa-grp2')
    sel.innerHTML = '<option value="non-Water">non-Water</option>'
    ;(d.residues || []).forEach(res => {
      const o = document.createElement('option'); o.value = res; o.textContent = res
      sel.appendChild(o)
    })
    if (d.residues && d.residues.length) sel.value = d.residues[0]
    // Also sync to per-tool g2 selectors (hbond acceptor, dist group 2)
    ;['aa-hb-g2','aa-dist-g2'].forEach(id => {
      const ps = document.getElementById(id)
      if (!ps) return
      const existing = new Set(Array.from(ps.options).map(o => o.value))
      ;(d.residues || []).forEach(res => {
        if (!existing.has(res)) {
          const o = document.createElement('option'); o.value = res; o.textContent = res
          ps.appendChild(o)
        }
      })
      if (d.residues && d.residues.length) ps.value = d.residues[0]
    })
    st.textContent = `Detected: ${(d.residues||[]).join(', ') || 'none'}`
  } catch(e) { st.textContent = 'Failed: ' + e.message }
}

// ── Copy fields from Analysis tab ──
function aaCopyFromAnalysis() {
  const fields = [['an-traj','aa-traj'],['an-tpr','aa-tpr'],
                  ['an-edr','aa-edr'],['an-outdir','aa-outdir']]
  let copied = 0
  fields.forEach(([src,dst]) => {
    const v = document.getElementById(src)?.value?.trim()
    if (v) { document.getElementById(dst).value = v; copied++ }
  })
  const st = document.getElementById('aa-copy-status')
  st.textContent = copied ? `✓ ${copied} fields copied` : 'Nothing to copy'
  setTimeout(() => st.textContent = '', 2000)
}

// ── Helpers ──
function _aaSetCardStatus(tid, state, icon) {
  // state: 'checked' | 'status-running' | 'status-done' | 'status-error'
  const card = document.querySelector(`#aa-check-grid [data-tid="${tid}"]`)
  if (!card) return
  card.classList.remove('checked','status-running','status-done','status-error')
  if (state) card.classList.add(state)
  const si = document.getElementById(`aa-si-${tid}`)
  if (si) si.textContent = icon || ''
}

function _aaSetProgress(done, total, label) {
  const pct = total > 0 ? Math.round(done / total * 100) : 0
  document.getElementById('aa-prog-fill').style.width  = pct + '%'
  document.getElementById('aa-prog-label').textContent = label
}

function _aaResetCardStatuses(tids) {
  tids.forEach(tid => _aaSetCardStatus(tid, 'checked', ''))
}

// Poll a job until done or error; resolves {result, error}
function _aaPollJob(jid) {
  return new Promise(resolve => {
    const iv = setInterval(async () => {
      if (_aaStopped) { clearInterval(iv); resolve({error:'Stopped by user'}); return }
      try {
        const r = await fetch(`/api/status/${jid}`)
        const d = await r.json()
        if (d.status === 'done')  { clearInterval(iv); resolve({result: d.result}); return }
        if (d.status === 'error') {
          clearInterval(iv)
          const errMsg = (d.log || []).filter(e => e.tag === 'error').map(e => e.msg).join('\n')
                         || d.result || 'Unknown error'
          resolve({error: errMsg}); return
        }
      } catch(e) { clearInterval(iv); resolve({error: String(e)}) }
    }, 1200)
  })
}

// ── Main run ──
// ── Per-tool option reader ──
function _aaGetToolOpts(tid) {
  const g  = id => { const el = document.getElementById(id); return el ? el.value : '' }
  const gn = id => { const el = document.getElementById(id); return el && el.value !== '' ? parseFloat(el.value) : null }
  const gi = id => { const el = document.getElementById(id); return el ? (parseInt(el.value) || 3) : 3 }
  switch (tid) {
    case 'rmsd':     return {grp: g('aa-rmsd-grp')}
    case 'rmsf':     return {grp: g('aa-rmsf-grp')}
    case 'rg':       return {grp: g('aa-rg-grp')}
    case 'hbond':    return {grp: g('aa-hb-g1'), grp2: g('aa-hb-g2')}
    case 'sasa':     return {grp: g('aa-sasa-grp')}
    case 'energy':   return {grp: 'Protein', eterm: g('aa-en-term')}
    case 'dist':     return {grp: g('aa-dist-g1'), grp2: g('aa-dist-g2')}
    case 'dssp':     return {grp: 'Protein'}
    case 'pca':      return {grp: g('aa-pca-grp'), n_clusters: gi('aa-pca-k')}
    case 'fel':      return {grp: g('aa-fel-grp'), target_pc1: gn('aa-fel-pc1'), target_pc2: gn('aa-fel-pc2')}
    case 'sys_stab': return {}
    case 'equil_all':return {}
    case 'prolif':   return {
        lig:    g('aa-plf-lig'),
        resid:  g('aa-plf-resid'),
        cutoff: (parseFloat(document.getElementById('aa-plf-cutoff')?.value) || 30) / 100,
        step:   parseInt(document.getElementById('aa-plf-step')?.value) || 2,
        radius: parseFloat(document.getElementById('aa-plf-radius')?.value) || 20,
      }
    case 'single_res': return {
        pdb:    g('aa-sr-pdb'),
        resid:  parseInt(document.getElementById('aa-sr-resid')?.value) || 0,
        cutoff: parseFloat(document.getElementById('aa-sr-cutoff')?.value) || 5.0,
      }
    default:         return {}
  }
}

async function aaRunAll() {
  // Collect selected tools in AA_TOOLS order
  const selected = AA_TOOLS.filter(t => {
    const card = document.querySelector(`#aa-check-grid [data-tid="${t.tid}"]`)
    return card && card.querySelector('input[type=checkbox]').checked
  })
  if (!selected.length) { alert('Select at least one analysis.'); return }

  const traj   = document.getElementById('aa-traj').value.trim()
  const tpr    = document.getElementById('aa-tpr').value.trim()
  const edr    = document.getElementById('aa-edr').value.trim()
  const outdir = document.getElementById('aa-outdir').value.trim() || 'analysis_output'

  if (!traj && !tpr) { alert('Enter at least Trajectory and TPR paths.'); return }

  // Reset state
  _aaStopped    = false
  _aaCurrentJid = null
  _aaResults    = {}

  // UI: start
  document.getElementById('aa-run-btn').style.display  = 'none'
  document.getElementById('aa-stop-btn').style.display = ''
  document.getElementById('aa-progress-wrap').style.display = ''
  document.getElementById('aa-results-wrap').style.display  = 'none'
  Object.keys(_charts).filter(k => k.startsWith('aa-cv-')).forEach(_aaDestroyChart)
  document.getElementById('aa-results-grid').innerHTML = ''
  _aaResetCardStatuses(selected.map(t => t.tid))
  _aaSetProgress(0, selected.length, `Starting… (0 / ${selected.length})`)

  const total = selected.length
  let done = 0

  for (const tool of selected) {
    if (_aaStopped) break

    const {tid, label} = tool
    _aaSetCardStatus(tid, 'status-running', '⏳')
    _aaSetProgress(done, total, `Running ${done + 1} of ${total}: ${label}`)

    // Dispatch job
    let jid = null
    try {
      const opts = _aaGetToolOpts(tid)
      let endpoint = '/api/run-analysis'
      let body = {tid, traj, tpr, edr, outdir, ...opts}

      if (tid === 'prolif') {
        endpoint = '/api/run-prolif'
        if (!opts.lig && !opts.resid) {
          _aaSetCardStatus(tid, 'status-error', '✗')
          _aaResults[tid] = {error: 'ProLIF: enter ligand resname or resid in the card options.', label}
          done++; continue
        }
        body = {traj, tpr, outdir, ...opts}
      } else if (tid === 'single_res') {
        endpoint = '/api/run-single-res'
        if (!opts.pdb) {
          _aaSetCardStatus(tid, 'status-error', '✗')
          _aaResults[tid] = {error: 'Single Residue: enter a PDB file path in the card options.', label}
          done++; continue
        }
        if (!opts.resid) {
          _aaSetCardStatus(tid, 'status-error', '✗')
          _aaResults[tid] = {error: 'Single Residue: enter a target residue ID in the card options.', label}
          done++; continue
        }
        body = {outdir, ...opts}
      }

      const r    = await fetch(endpoint, {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify(body)
      })
      const d = await r.json()
      if (d.error) throw new Error(d.error)
      jid = d.job_id
    } catch(e) {
      _aaSetCardStatus(tid, 'status-error', '✗')
      _aaResults[tid] = {error: String(e.message || e), label}
      done++; continue
    }

    _aaCurrentJid = jid
    const {result, error} = await _aaPollJob(jid)
    _aaCurrentJid = null

    if (error) {
      _aaSetCardStatus(tid, 'status-error', '✗')
      _aaResults[tid] = {error, label}
    } else {
      _aaSetCardStatus(tid, 'status-done', '✓')
      _aaResults[tid] = {result, label}
    }

    // Show / update this tool's result card immediately
    _aaRenderOneTool(tid)

    done++
    _aaSetProgress(done, total, _aaStopped
      ? 'Stopped.'
      : done === total
        ? `Complete — ${done} of ${total} finished`
        : `Running ${done + 1} of ${total}: ${selected[done]?.label || ''}`)
  }

  // UI: finish
  document.getElementById('aa-run-btn').style.display  = ''
  document.getElementById('aa-stop-btn').style.display = 'none'
  if (!_aaStopped) _aaSetProgress(total, total, `Done — ${done} of ${total} analyses complete`)
}

// ── Stop ──
function aaStop() {
  _aaStopped = true
  if (_aaCurrentJid) {
    fetch(`/api/stop/${_aaCurrentJid}`, {method:'POST'}).catch(()=>{})
  }
  document.getElementById('aa-run-btn').style.display  = ''
  document.getElementById('aa-stop-btn').style.display = 'none'
  document.getElementById('aa-prog-label').textContent = 'Stopped by user.'
}

// ── Render placeholder (Phase 3 fills this) ──
// ── Chart colour palette ──
const _AA_PALETTE = ['#7c3aed','#059669','#f59e0b','#3b82f6','#e11d48','#0891b2','#84cc16']

const _AA_LINE_TIDS   = new Set(['rmsd','rmsf','rg','sasa','energy','dist','hbond'])
const _AA_PANEL_TIDS  = new Set(['sys_stab','equil_all'])
const _AA_IMAGE_TIDS  = new Set(['pca','fel'])

// Destroy a chart stored under a key and remove from _charts
function _aaDestroyChart(key) {
  if (_charts[key]) { try { _charts[key].destroy() } catch(e) {} ; delete _charts[key] }
}

// Build a Chart.js line chart inside a canvas that is already in the DOM
function _aaMakeLineChart(canvasId, data, ylabels, xlabel, ylabel, stacked, palette) {
  _aaDestroyChart(canvasId)
  const ctx = document.getElementById(canvasId)
  if (!ctx || !data || data.length < 2) return
  const xs = data[0]
  const _pal = palette || _AA_PALETTE
  const datasets = data.slice(1).map((ys, i) => ({
    label       : ylabels && ylabels[i] ? ylabels[i] : (ylabel || 'Value'),
    data        : xs.map((x, j) => ({x, y: ys[j]})),
    borderColor : _pal[i % _pal.length],
    backgroundColor: stacked
      ? _pal[i % _pal.length] + '55'
      : _pal[i % _pal.length] + '22',
    borderWidth : 1.8,
    pointRadius : 0,
    tension     : 0.3,
    fill        : !!stacked,
  }))
  _charts[canvasId] = new Chart(ctx, {
    type: 'line',
    data: {datasets},
    options: {
      responsive  : true,
      maintainAspectRatio: false,
      animation   : false,
      interaction : {mode:'index', intersect:false},
      parsing     : false,
      scales: {
        x: {type:'linear', title:{display:!!xlabel, text:xlabel||'', font:{size:11}},
            ticks:{maxTicksLimit:8, font:{size:10}}},
        y: {stacked:!!stacked,
            title:{display:!!(ylabel), text:ylabel||'', font:{size:11}},
            ticks:{maxTicksLimit:6, font:{size:10}}},
      },
      plugins: {
        legend : {display: datasets.length > 1, labels:{font:{size:11}}},
        tooltip: {callbacks:{label: ctx => `${ctx.dataset.label}: ${(+ctx.parsed.y).toFixed(3)}`}},
      },
    },
  })
}

// Build one result card element (does not touch DOM yet)
function _aaBuildCard(tid, label, result, error) {
  const card = document.createElement('div')

  // ── Error ──────────────────────────────────────────────────────
  if (error) {
    card.className = 'aa-result-card error-card'
    card.innerHTML = `<h4>✗ ${label}</h4><div class="aa-error-msg">${error}</div>`
    return card
  }

  card.className = 'aa-result-card'

  // ── 4-panel (sys_stab / equil_all) ────────────────────────────
  if (_AA_PANEL_TIDS.has(tid)) {
    card.innerHTML = `<h4>📊 ${label}</h4><div class="aa-mini-grid" id="aa-mg-${tid}"></div>`
    return card   // canvases inserted after DOM append (need offsetWidth > 0)
  }

  // ── Image (pca / fel) ─────────────────────────────────────────
  if (_AA_IMAGE_TIDS.has(tid)) {
    const icon = tid === 'fel' ? '🌄' : '🔵'
    let inner = `<h4>${icon} ${label}</h4>`
    if (result.plot_png) {
      inner += `<img src="/api/image?path=${encodeURIComponent(result.plot_png)}"
        style="width:100%;border-radius:8px;margin-top:6px"
        onerror="this.style.display='none'"/>`
    } else {
      inner += `<p style="font-size:.74rem;color:var(--text-xs);margin-top:6px">No plot generated</p>`
    }
    if (tid === 'pca' && result.explained && result.explained.length >= 2) {
      inner += `<div style="font-size:.7rem;color:var(--text-sm);margin-top:8px">
        PC1: ${result.explained[0].toFixed(1)}% &nbsp;|&nbsp;
        PC2: ${result.explained[1].toFixed(1)}% explained variance</div>`
    }
    card.innerHTML = inner
    return card
  }

  // ── DSSP image (when Python rendered a plot) ──────────────────
  if (tid === 'dssp' && result && result.plot_png) {
    let inner = `<h4>🧬 ${label}</h4>`
    inner += `<img src="/api/image?path=${encodeURIComponent(result.plot_png)}"
      style="width:100%;border-radius:8px;margin-top:6px"
      onerror="this.style.display='none'"/>`
    card.innerHTML = inner
    return card
  }

  // ── ProLIF result ─────────────────────────────────────────────
  if (tid === 'prolif') {
    const interactions = result.interactions || []
    let inner = `<h4>🔗 ${label}</h4>`
    inner += `<p style="font-size:.72rem;color:var(--text-xs);margin-bottom:8px">
      Saved: <code>${result.csv_path||''}</code>
      ${result.barcode_path ? ' &nbsp;|&nbsp; Barcode: <code>'+result.barcode_path+'</code>' : ''}
      &nbsp;|&nbsp; ${result.total_frames||0} frames</p>`
    if (!interactions.length) {
      inner += `<p style="font-size:.74rem;color:var(--text-xs)">No interactions above cutoff.</p>`
    } else {
      inner += `<table style="width:100%;border-collapse:collapse;font-size:.74rem">
        <tr style="background:var(--bg)">
          <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Residue</th>
          <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Interaction</th>
          <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Occupancy</th>
        </tr>`
      interactions.forEach(([res, itype, occ]) => {
        const pct = (occ*100).toFixed(1)
        const clr = occ>=0.6 ? '#16a34a' : occ>=0.3 ? '#d97706' : '#6b7280'
        inner += `<tr style="border-bottom:1px solid var(--border)">
          <td style="padding:4px 10px;font-family:var(--mono);font-size:.73rem">${res}</td>
          <td style="padding:4px 10px;color:${clr};font-weight:600">${itype}</td>
          <td style="padding:4px 10px">
            <div style="display:flex;align-items:center;gap:6px">
              <div style="flex:1;height:8px;background:var(--border);border-radius:4px">
                <div style="width:${pct}%;height:100%;background:${clr};border-radius:4px"></div>
              </div>
              <span style="min-width:40px;color:${clr};font-weight:600">${pct}%</span>
            </div>
          </td>
        </tr>`
      })
      inner += `</table>`
    }
    card.innerHTML = inner
    return card
  }

  // ── Single Residue result ─────────────────────────────────────
  if (tid === 'single_res') {
    const rows = result.interactions || []
    const colourMap = {'H-bond / Salt bridge':'#16a34a','Hydrophobic / vdW':'#d97706','Weak contact':'#6b7280'}
    let inner = `<h4>🔍 ${label} — Residue ${result.resid}</h4>`
    inner += `<p style="font-size:.72rem;color:var(--text-xs);margin-bottom:8px">
      Saved: <code>${result.out_path||''}</code> &nbsp;|&nbsp;
      ${rows.length} interactions within ${result.cutoff}Å &nbsp;
      <span style="color:#16a34a">●</span> H-bond &lt;3.5Å &nbsp;
      <span style="color:#d97706">●</span> vdW &lt;4.5Å</p>`
    if (!rows.length) {
      inner += `<p style="font-size:.74rem;color:var(--text-xs)">No interactions found within cutoff.</p>`
    } else {
      inner += `<table style="width:100%;border-collapse:collapse;font-size:.74rem">
        <tr style="background:var(--bg)">
          <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Residue</th>
          <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">ResID</th>
          <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Distance</th>
          <th style="padding:5px 10px;text-align:left;border-bottom:2px solid var(--border);color:var(--text-sm)">Type</th>
        </tr>`
      rows.forEach(([rn, rid, dist, itype]) => {
        const clr = colourMap[itype] || '#6b7280'
        inner += `<tr style="border-bottom:1px solid var(--border)">
          <td style="padding:4px 10px;font-family:var(--mono);font-size:.73rem;font-weight:600">${rn}</td>
          <td style="padding:4px 10px;font-family:var(--mono);font-size:.73rem">${rid}</td>
          <td style="padding:4px 10px;font-family:var(--mono)">${dist.toFixed(2)}Å</td>
          <td style="padding:4px 10px;color:${clr};font-weight:600">${itype}</td>
        </tr>`
      })
      inner += `</table>`
    }
    card.innerHTML = inner
    return card
  }

  // ── Standard line chart ───────────────────────────────────────
  card.innerHTML = `<h4>📈 ${label}</h4>
    <div style="position:relative;height:360px"><canvas id="aa-cv-${tid}" style="width:100%;height:100%"></canvas></div>`
  return card
}

// ── Wire chart(s) for one tool — called after card is in the DOM ──
function _aaWireChart(tid, result) {
  if (_AA_PANEL_TIDS.has(tid)) {
    const mg = document.getElementById(`aa-mg-${tid}`)
    if (!mg) return
    ;(result.panels || []).forEach((panel, i) => {
      const mini = document.createElement('div')
      mini.className = 'aa-mini-chart'
      if (panel.error) {
        mini.innerHTML = `<h5>${panel.term}</h5>
          <div style="font-size:.68rem;color:var(--red)">${panel.error}</div>`
      } else {
        const cid = `aa-cv-${tid}-${i}`
        mini.innerHTML = `<h5>${panel.term}</h5>
          <div style="position:relative;height:220px"><canvas id="${cid}" style="width:100%;height:100%"></canvas></div>`
        mg.appendChild(mini)
        _aaMakeLineChart(cid, panel.data, panel.ylabels, panel.xlabel, panel.ylabel, false)
        return
      }
      mg.appendChild(mini)
    })
    return
  }
  if (_AA_IMAGE_TIDS.has(tid)) return
  if (tid === 'prolif' || tid === 'single_res') return
  if (tid === 'dssp') {
    if (result.plot_png) return
    const cid = `aa-cv-${tid}`
    _aaMakeLineChart(cid, result.data, result.ylabels, result.xlabel, result.ylabel, true,
      ['#94a3b8','#f59e0b','#3b82f6','#7c3aed'])
    return
  }
  const cid = `aa-cv-${tid}`
  _aaMakeLineChart(cid, result.data, result.ylabels, result.xlabel, result.ylabel, false)
}

// ── Render or update a single tool's card in the results grid ──
function _aaRenderOneTool(tid) {
  const entry = _aaResults[tid]
  if (!entry) return
  const {result, error, label} = entry

  const wrap = document.getElementById('aa-results-wrap')
  const grid = document.getElementById('aa-results-grid')
  wrap.style.display = ''

  // Check if a card for this tid already exists — update it
  const existing = grid.querySelector(`[data-aa-tid="${tid}"]`)
  if (existing) {
    // Destroy any existing charts for this tid before replacing
    _aaDestroyChart(`aa-cv-${tid}`)
    ;[0,1,2,3].forEach(i => _aaDestroyChart(`aa-cv-${tid}-${i}`))
    const card = _aaBuildCard(tid, label, result, error)
    card.dataset.aaTid = tid
    grid.replaceChild(card, existing)
    if (!error) _aaWireChart(tid, result)
    return
  }

  // Find the correct insertion position (maintain AA_TOOLS order)
  const card = _aaBuildCard(tid, label, result, error)
  card.dataset.aaTid = tid

  // Insert before the first card whose tid comes after this one in AA_TOOLS
  const order = AA_TOOLS.map(t => t.tid)
  const myIdx = order.indexOf(tid)
  const cards = [...grid.querySelectorAll('[data-aa-tid]')]
  let insertBefore = null
  for (const c of cards) {
    if (order.indexOf(c.dataset.aaTid) > myIdx) { insertBefore = c; break }
  }
  if (insertBefore) grid.insertBefore(card, insertBefore)
  else grid.appendChild(card)

  if (!error) _aaWireChart(tid, result)
}

function aaRenderResults() {
  const grid = document.getElementById('aa-results-grid')
  // Destroy all old AA charts
  Object.keys(_charts).filter(k => k.startsWith('aa-cv-')).forEach(_aaDestroyChart)
  grid.innerHTML = ''
  document.getElementById('aa-results-wrap').style.display = ''
  AA_TOOLS.forEach(({tid, label}) => {
    if (!_aaResults[tid]) return
    const {result, error} = _aaResults[tid]
    const card = _aaBuildCard(tid, label, result, error)
    card.dataset.aaTid = tid
    grid.appendChild(card)
  })
  AA_TOOLS.forEach(({tid}) => {
    if (!_aaResults[tid] || _aaResults[tid].error) return
    _aaWireChart(tid, _aaResults[tid].result)
  })
}

// ── Save Report (PDF A4) ─────────────────────────────────────────
async function aaSaveReport() {
  if (!window.jspdf) { alert('PDF library not loaded yet — please wait a moment and try again.'); return }
  const { jsPDF } = window.jspdf

  const btn = document.getElementById('aa-report-btn')
  btn.disabled = true; btn.textContent = '⏳ Building PDF…'

  try {
    const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' })

    // ── Layout constants ──────────────────────────────────────────
    const PW = 210, PH = 297
    const ML = 14, MR = 14
    const COL_GAP = 6
    const CW2 = (PW - ML - MR - COL_GAP) / 2
    const CW1 = PW - ML - MR
    const CHART_H   = 62
    const TITLE_H   = 7
    const BLOCK_H   = TITLE_H + CHART_H + 4
    const PANEL_H   = TITLE_H + CHART_H * 2 + 10
    const PAGE_TOP_N = 16
    const PAGE_BOT   = PH - 12

    // ── Metadata helpers ──────────────────────────────────────────
    function _v(id, fallback) {
      fallback = fallback !== undefined ? fallback : '—'
      const el = document.getElementById(id)
      if (!el) return fallback
      if (el.type === 'checkbox') return el.checked ? 'Yes' : 'No'
      return el.value.trim() || fallback
    }
    function _stepsInfo(id) {
      const s = parseInt(_v(id, '0')) || 0
      const ps = s * 0.002, ns = ps / 1000
      const time = ns >= 1 ? (+ns.toPrecision(4)) + ' ns'
                            : (+ps.toPrecision(4)) + ' ps'
      return { steps: s.toLocaleString(), time }
    }
    function _trunc(str, n) {
      str = String(str)
      return str.length > n ? '\u2026' + str.slice(-(n - 1)) : str
    }

    // ── Collect all metadata ──────────────────────────────────────
    const projNameRaw = _v('proj-name')
    const projPath    = (document.getElementById('proj-display') || {}).textContent || _v('base-dir')
    const meta = {
      project:     projNameRaw,
      projPath:    projPath.trim() || '—',
      pdb:         _v('pdb-path'),
      ff:          _v('ff'),
      water:       _v('water'),
      boxtype:     _v('boxtype'),
      boxdist:     _v('boxdist') + ' nm',
      temp:        _v('temp') + ' K',
      pres:        _v('pres') + ' bar',
      em:          _stepsInfo('em-steps'),
      nvt:         _stepsInfo('nvt-steps'),
      npt:         _stepsInfo('npt-steps'),
      md:          _stepsInfo('md-steps'),
      cpuThreads:  _v('cpu-threads') === '0' ? 'Auto' : _v('cpu-threads'),
      nRuns:       _v('n-runs'),
      skipProd:    _v('skip-prod'),
      skipMd:      _v('skip-md'),
      removeWater: _v('remove-water'),
      traj:        _v('aa-traj'),
      tpr:         _v('aa-tpr'),
      edr:         _v('aa-edr'),
      outdir:      _v('aa-outdir'),
      generated:   new Date().toLocaleString(),
    }

    // ─────────────────────────────────────────────────────────────
    //  PAGE 1 — Cover / Simulation Metadata
    // ─────────────────────────────────────────────────────────────

    // Hero banner
    doc.setFillColor(124, 58, 237)
    doc.rect(0, 0, PW, 50, 'F')
    doc.setFillColor(167, 139, 250)
    doc.rect(0, 50, PW, 2.5, 'F')

    doc.setTextColor(255, 255, 255)
    doc.setFontSize(22); doc.setFont('helvetica', 'bold')
    doc.text('MD Analysis Report', ML, 20)
    doc.setFontSize(13); doc.setFont('helvetica', 'normal')
    doc.text(meta.project !== '—' ? meta.project : 'Unnamed Project', ML, 33)
    doc.setFontSize(8)
    doc.text('Generated: ' + meta.generated, ML, 43)
    doc.setTextColor(0, 0, 0)

    let y = 62

    // Section title helper
    function _sec(title) {
      doc.setFillColor(245, 243, 255)
      doc.rect(ML, y - 5, CW1, 8, 'F')
      doc.setFillColor(124, 58, 237)
      doc.rect(ML, y - 5, 3, 8, 'F')
      doc.setFontSize(8); doc.setFont('helvetica', 'bold')
      doc.setTextColor(91, 33, 182)
      doc.text(title, ML + 6, y)
      doc.setTextColor(0, 0, 0)
      y += 7
    }

    // Two-column key-value rows
    function _kv2(pairs) {
      const half = CW1 / 2
      for (let i = 0; i < pairs.length; i += 2) {
        const [l1, v1] = pairs[i]
        const [l2, v2] = pairs[i + 1] || ['', '']
        doc.setFontSize(6.8); doc.setFont('helvetica', 'bold'); doc.setTextColor(100, 100, 100)
        doc.text(l1, ML + 2, y)
        if (l2) doc.text(l2, ML + 2 + half, y)
        doc.setFontSize(7.5); doc.setFont('helvetica', 'normal'); doc.setTextColor(20, 20, 20)
        doc.text(_trunc(v1, 38), ML + 2, y + 4.5)
        if (v2) doc.text(_trunc(v2, 38), ML + 2 + half, y + 4.5)
        y += 10
      }
    }

    // ── 1. Project ────────────────────────────────────────────────
    _sec('PROJECT')
    _kv2([
      ['Project Name',    meta.project],
      ['Output Path',     meta.projPath],
      ['Input PDB',       meta.pdb],
      ['Analysis Output', meta.outdir],
    ])
    y += 2

    // ── 2. System Setup ───────────────────────────────────────────
    _sec('SYSTEM SETUP')
    _kv2([
      ['Force Field',   meta.ff],
      ['Water Model',   meta.water],
      ['Box Type',      meta.boxtype],
      ['Box Distance',  meta.boxdist],
      ['Temperature',   meta.temp],
      ['Pressure',      meta.pres],
    ])
    y += 2

    // ── 3. Simulation Protocol — table ────────────────────────────
    _sec('SIMULATION PROTOCOL')
    y += 1
    const tC = [ML + 2, ML + 44, ML + 90, ML + 130, ML + 158]
    const tH = ['Stage', 'Steps', 'Simulation Time', 'dt', 'Integrator']
    doc.setFontSize(7); doc.setFont('helvetica', 'bold'); doc.setTextColor(91, 33, 182)
    tH.forEach((h, i) => doc.text(h, tC[i], y))
    y += 1.5
    doc.setDrawColor(167, 139, 250); doc.setLineWidth(0.25)
    doc.line(ML, y, PW - MR, y)
    y += 5
    const stageRows = [
      ['Energy Min.',  meta.em.steps,  meta.em.time,  '\u2014',       'steep'],
      ['NVT Equil.',   meta.nvt.steps, meta.nvt.time, '0.002 ps', 'md'],
      ['NPT Equil.',   meta.npt.steps, meta.npt.time, '0.002 ps', 'md'],
      ['Production MD',meta.md.steps,  meta.md.time,  '0.002 ps', 'md'],
    ]
    doc.setTextColor(0, 0, 0)
    stageRows.forEach((row, ri) => {
      if (ri % 2 === 0) {
        doc.setFillColor(249, 247, 255)
        doc.rect(ML, y - 4.5, CW1, 7, 'F')
      }
      // Bold the Production row
      doc.setFontSize(7.5)
      doc.setFont('helvetica', ri === 3 ? 'bold' : 'normal')
      row.forEach((cell, i) => doc.text(String(cell), tC[i], y))
      y += 7
    })
    y += 4

    // ── 4. Run Settings ───────────────────────────────────────────
    _sec('RUN SETTINGS')
    _kv2([
      ['CPU Threads',       meta.cpuThreads],
      ['Simulation Runs',   meta.nRuns],
      ['Skip Production MD',meta.skipProd],
      ['Topology Only',     meta.skipMd],
      ['Remove Water',      meta.removeWater],
      ['', ''],
    ])
    y += 2

    // ── 5. Analysis Input Files ───────────────────────────────────
    _sec('ANALYSIS INPUT FILES')
    y += 1
    ;[
      ['Trajectory (.xtc/.trr)', meta.traj],
      ['TPR File (.tpr)',         meta.tpr],
      ['Energy File (.edr)',      meta.edr],
    ].forEach(([lbl, val]) => {
      doc.setFontSize(6.8); doc.setFont('helvetica', 'bold'); doc.setTextColor(100, 100, 100)
      doc.text(lbl, ML + 2, y)
      doc.setFontSize(7.5); doc.setFont('helvetica', 'normal'); doc.setTextColor(20, 20, 20)
      doc.text(_trunc(val, 68), ML + 2, y + 4.5)
      y += 10
    })
    y += 2

    // ── 6. Analyses in this report ────────────────────────────────
    _sec('ANALYSES INCLUDED IN THIS REPORT')
    y += 2
    const successTools = AA_TOOLS.filter(t => _aaResults[t.tid] && !_aaResults[t.tid].error)
    const failTools    = AA_TOOLS.filter(t => _aaResults[t.tid] &&  _aaResults[t.tid].error)
    const pillW = 56, pillH = 7, pillCols = 3, pillGap = (CW1 - pillW * pillCols) / (pillCols - 1)
    successTools.forEach((tool, i) => {
      const px = ML + (i % pillCols) * (pillW + pillGap)
      const py = y + Math.floor(i / pillCols) * (pillH + 3)
      doc.setFillColor(236, 253, 245); doc.setDrawColor(16, 163, 74); doc.setLineWidth(0.2)
      doc.roundedRect(px, py - 5, pillW, pillH, 1.5, 1.5, 'FD')
      doc.setFontSize(7); doc.setFont('helvetica', 'bold'); doc.setTextColor(15, 118, 55)
      doc.text('OK  ' + tool.label.replace(/[^\x00-\x7F]/g, ''), px + 2.5, py)
    })
    y += Math.ceil(successTools.length / pillCols) * (pillH + 3) + 2
    if (failTools.length) {
      failTools.forEach((tool, i) => {
        const px = ML + (i % pillCols) * (pillW + pillGap)
        const py = y + Math.floor(i / pillCols) * (pillH + 3)
        doc.setFillColor(255, 241, 242); doc.setDrawColor(220, 38, 38); doc.setLineWidth(0.2)
        doc.roundedRect(px, py - 5, pillW, pillH, 1.5, 1.5, 'FD')
        doc.setFontSize(7); doc.setFont('helvetica', 'bold'); doc.setTextColor(185, 28, 28)
        doc.text('ERR  ' + tool.label.replace(/[^\x00-\x7F]/g, ''), px + 2.5, py)
      })
      y += Math.ceil(failTools.length / pillCols) * (pillH + 3)
    }

    // Page 1 footer
    doc.setFontSize(6.5); doc.setFont('helvetica', 'normal'); doc.setTextColor(170, 170, 170)
    doc.text('GROMACS MD Pipeline  \u2022  Auto Analysis Report  \u2022  Page 1', ML, PH - 7)
    doc.setTextColor(0, 0, 0)

    // ─────────────────────────────────────────────────────────────
    //  PAGES 2+ — Charts
    // ─────────────────────────────────────────────────────────────

    let pageNum = 1
    function _newChartPage() {
      pageNum++
      doc.addPage()
      // Header band
      doc.setFillColor(124, 58, 237)
      doc.rect(0, 0, PW, 9, 'F')
      doc.setFillColor(167, 139, 250)
      doc.rect(0, 9, PW, 1.5, 'F')
      doc.setFontSize(7.5); doc.setFont('helvetica', 'bold'); doc.setTextColor(255, 255, 255)
      const pName = meta.project !== '—' ? meta.project + '  \u2022  ' : ''
      doc.text(pName + 'MD Analysis Report', ML, 6.5)
      doc.text('Page ' + pageNum, PW - MR - 14, 6.5)
      doc.setTextColor(0, 0, 0)
    }

    function _canvasPng(id) {
      const el = document.getElementById(id)
      return el ? el.toDataURL('image/png') : null
    }
    async function _fetchPng(url) {
      try {
        const resp = await fetch(url)
        const blob = await resp.blob()
        return await new Promise(res => {
          const r = new FileReader(); r.onloadend = () => res(r.result); r.readAsDataURL(blob)
        })
      } catch { return null }
    }

    _newChartPage()
    let col = 0, cy = PAGE_TOP_N

    function _ensureSpace(h) {
      if (cy + h > PAGE_BOT) { _newChartPage(); cy = PAGE_TOP_N; col = 0 }
    }
    function _flushRow() {
      if (col === 1) { col = 0; cy += BLOCK_H + 4 }
    }
    function _cardTitle(label, x, ty) {
      doc.setFontSize(8); doc.setFont('helvetica', 'bold'); doc.setTextColor(70, 70, 70)
      doc.text(label.replace(/[^\x00-\x7F]/g, ''), x, ty)
      doc.setTextColor(0, 0, 0)
    }

    const tools = AA_TOOLS.filter(t => _aaResults[t.tid] && !_aaResults[t.tid].error)

    for (const tool of tools) {
      const { tid, label } = tool
      const { result } = _aaResults[tid]

      // ─ 4-panel ───────────────────────────────────────────────
      if (_AA_PANEL_TIDS.has(tid)) {
        _flushRow()
        _ensureSpace(PANEL_H + 6)
        _cardTitle(label, ML, cy + 5)
        // Use original panel index for canvas ID and grid position so that
        // errored sub-panels (which have no canvas) don't shift subsequent slots.
        let slot = 0
        ;(result.panels || []).slice(0, 4).forEach((panel, origIdx) => {
          if (panel.error) return   // skip — no canvas was created for this panel
          const px = ML + (slot % 2) * (CW2 + COL_GAP)
          const py = cy + TITLE_H + 2 + Math.floor(slot / 2) * (CHART_H + 6)
          // Canvas ID always uses the ORIGINAL index from _aaWireChart
          const img = _canvasPng('aa-cv-' + tid + '-' + origIdx)
          if (img) {
            doc.setDrawColor(220, 215, 235); doc.setLineWidth(0.3)
            doc.roundedRect(px, py, CW2, CHART_H, 2, 2)
            doc.addImage(img, 'PNG', px, py, CW2, CHART_H)
          }
          doc.setFontSize(6.5); doc.setFont('helvetica', 'bold'); doc.setTextColor(110, 110, 110)
          doc.text(String(panel.term || ''), px + 1, py - 1.5)
          doc.setTextColor(0, 0, 0)
          slot++
        })
        cy += PANEL_H + 6; col = 0
        continue
      }

      // ─ Server image (PCA / FEL / DSSP) ──────────────────────
      if ((_AA_IMAGE_TIDS.has(tid) || tid === 'dssp') && result && result.plot_png) {
        _flushRow()
        const imgH = CHART_H + 16
        _ensureSpace(TITLE_H + imgH + 8)
        _cardTitle(label, ML, cy + 5)
        const imgData = await _fetchPng('/api/image?path=' + encodeURIComponent(result.plot_png))
        if (imgData) {
          doc.setDrawColor(220, 215, 235); doc.setLineWidth(0.3)
          doc.roundedRect(ML, cy + TITLE_H + 2, CW1, imgH, 2, 2)
          doc.addImage(imgData, 'PNG', ML, cy + TITLE_H + 2, CW1, imgH)
        }
        cy += TITLE_H + imgH + 8; col = 0
        continue
      }

      // ─ ProLIF / Single Residue (table) ───────────────────────
      if (tid === 'prolif' || tid === 'single_res') {
        _flushRow()
        const rows = result.interactions || []
        _ensureSpace(TITLE_H + 10 + Math.min(rows.length, 25) * 5.5)
        _cardTitle(label, ML, cy + 5)
        let ty = cy + TITLE_H + 6
        const isProlif = tid === 'prolif'
        const headers = isProlif ? ['Residue','Interaction','Occupancy'] : ['Residue','ResID','Distance','Type']
        const widths  = isProlif ? [64, 64, 58] : [50, 42, 48, 46]
        doc.setFontSize(7); doc.setFont('helvetica', 'bold'); doc.setTextColor(91, 33, 182)
        let tx = ML
        headers.forEach((h, i) => { doc.text(h, tx, ty); tx += widths[i] })
        ty += 1.5; doc.setDrawColor(160, 140, 210); doc.setLineWidth(0.25)
        doc.line(ML, ty, PW - MR, ty); ty += 4
        doc.setFont('helvetica', 'normal'); doc.setTextColor(0, 0, 0)
        rows.slice(0, 28).forEach(row => {
          if (ty + 6 > PAGE_BOT) { _newChartPage(); ty = PAGE_TOP_N }
          tx = ML
          const cells = Array.isArray(row)
            ? row.map(v => (typeof v === 'number' ? v.toFixed(2) : String(v)))
            : Object.values(row).map(v => (typeof v === 'number' ? v.toFixed(2) : String(v)))
          cells.forEach((c, i) => { doc.text(c.slice(0, 22), tx, ty); tx += widths[i] || 44 })
          ty += 5.5
        })
        if (rows.length > 28) {
          doc.setFontSize(6.5); doc.setTextColor(130, 130, 130)
          doc.text('\u2026 ' + (rows.length - 28) + ' more rows', ML, ty)
          doc.setTextColor(0, 0, 0); ty += 5
        }
        cy = ty + 6; col = 0
        continue
      }

      // ─ Standard line chart ───────────────────────────────────
      const img = _canvasPng('aa-cv-' + tid)
      if (!img) continue
      _ensureSpace(BLOCK_H + 4)
      const x = ML + col * (CW2 + COL_GAP)
      _cardTitle(label, x, cy + 5)
      doc.setDrawColor(220, 215, 235); doc.setLineWidth(0.3)
      doc.roundedRect(x, cy + TITLE_H + 1, CW2, CHART_H, 2, 2)
      doc.addImage(img, 'PNG', x, cy + TITLE_H + 1, CW2, CHART_H)
      col++
      if (col >= 2) { col = 0; cy += BLOCK_H + 4 }
    }

    // Flush last half-row
    if (col === 1) cy += BLOCK_H + 4

    // ── "Page N of Total" on every chart page ─────────────────────
    const totalPages = doc.getNumberOfPages()
    for (let p = 2; p <= totalPages; p++) {
      doc.setPage(p)
      doc.setFontSize(6.5); doc.setFont('helvetica', 'normal'); doc.setTextColor(160, 160, 160)
      doc.text('Page ' + p + ' of ' + totalPages, PW - MR - 22, PH - 5)
      // Also patch page 1 footer with total
      doc.setTextColor(0, 0, 0)
    }
    // Fix page 1 footer now that we know totalPages
    doc.setPage(1)
    doc.setFontSize(6.5); doc.setFont('helvetica', 'normal'); doc.setTextColor(170, 170, 170)
    doc.text('Page 1 of ' + totalPages, PW - MR - 22, PH - 7)
    doc.setTextColor(0, 0, 0)

    const safeName = (meta.project !== '—' ? meta.project.replace(/[^a-zA-Z0-9_-]/g, '_') : 'md') + '_analysis_report.pdf'
    doc.save(safeName)
  } finally {
    btn.disabled = false; btn.textContent = '📄 Save Report (PDF)'
  }
}

// ── Init ──
initErrorChecks('pipe-err-grid', 'pipe');
initErrorChecks('rh-err-grid', 'rh');
initErrorChecks('pr-err-grid', 'pr');
updateProjPath()
;['aa-traj','aa-tpr','aa-edr','aa-outdir'].forEach(id => {
  const v = sessionStorage.getItem('aa_' + id)
  if (v) { const el = document.getElementById(id); if(el) el.value = v }
})
</script>
</body>
</html>"""

# ──────────────────────────────────────────
#  HTTP HANDLER
# ──────────────────────────────────────────
# ──────────────────────────────────────────
#  PROLIF WORKER
# ──────────────────────────────────────────
def _run_prolif_worker(jid, cfg):
    traj,tpr,outdir=cfg.get("traj",""),cfg.get("tpr",""),cfg.get("outdir","analysis_output")
    lig,resid=cfg.get("lig",""),cfg.get("resid","")
    cutoff,step,radius=float(cfg.get("cutoff",0.30)),int(cfg.get("step",2)),float(cfg.get("radius",20.0))
    prolif_env=cfg.get("prolif_env","prolif")
    prolifi_script=cfg.get("prolifi_script","prolifi.py")
    
    os.makedirs(outdir,exist_ok=True)
    job_log(jid,"info",f"Running ProLIF via {prolifi_script} in conda env: {prolif_env}")
    
    cmd=[
        "conda","run","-n",prolif_env,"python",prolifi_script,
        "--tpr",tpr,"--traj",traj,"--outdir",outdir,
        "--cutoff",str(cutoff),"--step",str(step),"--radius",str(radius)
    ]
    if resid: cmd.extend(["--resid",str(resid)])
    if lig: cmd.extend(["--lig",lig])
    
    try:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        job_set_proc(jid,proc)
        out,err=proc.communicate(timeout=3600)
        
        if proc.returncode != 0:
            job_done(jid, error=f"ProLIF error: {err[:500]}")
            return

        try:
            result = json.loads(out)
        except json.JSONDecodeError as e:
            job_done(jid, error=f"ProLIF returned non-JSON output: {e}\nOutput: {out[:300]}"); return
        csv_path=os.path.join(outdir,result['csv'])
        bc_path=os.path.join(outdir,result['barcode']) if result.get('barcode') else None
        
        job_log(jid,"ok",f"Found {len(result['interactions'])} interactions above {cutoff*100:.0f}% cutoff")
        job_log(jid,"ok",f"CSV: {csv_path}")
        if bc_path: job_log(jid,"ok",f"Barcode: {bc_path}")
        
        job_done(jid,result={
            "csv_path":csv_path,
            "barcode_path":bc_path,
            "interactions":result['interactions'],
            "total_frames":result['frames']
        })
    except subprocess.TimeoutExpired:
        proc.kill()
        job_done(jid,error="ProLIF timeout (>1h)")
    except Exception as e:
        import traceback
        job_done(jid,error=f"ProLIF execution failed: {traceback.format_exc()[-400:]}")


# ──────────────────────────────────────────
#  SINGLE RESIDUE INTERACTION WORKER
# ──────────────────────────────────────────
def _run_single_res_worker(jid, cfg):
    pdb    = cfg.get("pdb", "complex.pdb")
    resid  = int(cfg.get("resid", 0))
    cutoff = float(cfg.get("cutoff", 5.0))
    outdir = cfg.get("outdir", "analysis_output")
    os.makedirs(outdir, exist_ok=True)
    try:
        import MDAnalysis as mda
        import numpy as np
    except ImportError:
        job_done(jid, error="MDAnalysis not installed. Run: pip install MDAnalysis"); return
    try:
        if not os.path.exists(pdb):
            job_done(jid, error=f"PDB file not found: {pdb}"); return

        job_log(jid, "info", f"Loading PDB: {pdb}")
        u = mda.Universe(pdb)
        target  = u.select_atoms(f"resid {resid}")
        protein = u.select_atoms("protein")

        if len(target) == 0:
            job_done(jid, error=f"Residue {resid} not found in PDB."); return

        job_log(jid, "info", f"Target residue {resid}: {len(target)} atoms")
        neighbors = protein.select_atoms(f"around {cutoff} resid {resid}").residues
        job_log(jid, "info", f"Searching within {cutoff}Å…")

        results = []
        for res in neighbors:
            if res.resid == resid:
                continue
            dist = float(np.min(
                mda.lib.distances.distance_array(target.positions, res.atoms.positions)))
            if dist < 3.5:   itype = "H-bond / Salt bridge"
            elif dist < 4.5: itype = "Hydrophobic / vdW"
            else:             itype = "Weak contact"
            results.append([str(res.resname), int(res.resid), round(float(dist), 2), itype])

        results.sort(key=lambda x: x[2])
        job_log(jid, "ok", f"Found {len(results)} interacting residues")

        out_path = os.path.join(outdir, f"single_res_{resid}_interactions.txt")
        with open(out_path, "w") as f:
            f.write(f"Interactions for residue {resid} (cutoff={cutoff}Å)\n")
            f.write("-" * 60 + "\n")
            for rn, rid, dist, itype in results:
                f.write(f"{rn:<6} {rid:<6}  dist={dist:5.2f}Å  {itype}\n")
        job_log(jid, "ok", f"Results saved: {out_path}")

        job_done(jid, result={
            "resid":        resid,
            "cutoff":       cutoff,
            "out_path":     out_path,
            "interactions": results,
        })
    except Exception as e:
        import traceback
        job_done(jid, error=f"Single residue analysis failed: {traceback.format_exc()[-500:]}")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(code, json.dumps(data, cls=_NpEncoder).encode())

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    def do_GET(self):
        parsed = urlparse(self.path)
        p = parsed.path
        if p == "/":
            self._send(200, HTML.encode(), "text/html"); return
        if p.startswith("/api/status/"):
            jid = p.split("/")[-1]
            s = snap(jid)
            self._json(s if s else {"error":"not found"}, 200 if s else 404); return
        if p == "/api/image":
            params = parse_qs(parsed.query)
            fpath = params.get("path", [""])[0]
            if not fpath or not os.path.exists(fpath):
                self._send(404, b"Not found"); return
            ext  = fpath.rsplit('.', 1)[-1].lower()
            mime = {'png':'image/png','jpg':'image/jpeg','jpeg':'image/jpeg','svg':'image/svg+xml'}.get(ext,'image/png')
            with open(fpath, "rb") as f: img_data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(img_data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(img_data); return
        if p == "/api/download":
            params = parse_qs(parsed.query)
            fpath = params.get("path", [""])[0]
            if not fpath or not os.path.exists(fpath):
                self._send(404, b"Not found"); return
            with open(fpath, "rb") as f: data = f.read()
            fname = os.path.basename(fpath)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data); return
        self._send(404, b"Not found")

    def do_POST(self):
        try:
          self._do_post_inner()
        except Exception as e:
          try: self._json({"error": str(e)}, 500)
          except Exception: pass

    def _do_post_inner(self):
        p = urlparse(self.path).path

        if p == "/api/pick-file":
            d = self._body()
            ftypes = {
                "pdb":  [("PDB","*.pdb"),("All","*.*")],
                "traj": [("Trajectory","*.xtc *.trr"),("All","*.*")],
                "tpr":  [("TPR","*.tpr"),("All","*.*")],
                "edr":  [("EDR","*.edr"),("All","*.*")],
            }.get(d.get("kind",""), [("All","*.*")])
            self._json({"path": _tk_pick_file(ftypes)}); return

        if p == "/api/pick-dir":
            self._json({"path": _tk_pick_dir()}); return

        if p == "/api/gpu-info":
            # Use values cached at startup — avoids blocking nvidia-smi on every click
            self._json({"cuda": _AUTO_CUDA_VER, "gpus": detect_gpus(),
                        "auto_detected": _AUTO_HAS_CUDA}); return

        if p == "/api/detect-hetatm":
            d = self._body()
            pdb = d.get("pdb", "")
            if not os.path.exists(pdb):
                self._json({"error": f"PDB not found: {pdb}"}); return
            ligs, cofs = _classify_hetatm_residues(pdb)
            residues = ligs + cofs
            charges  = {}
            res_lines = defaultdict(list)
            try:
                with open(pdb) as f:
                    for line in f:
                        if line.startswith("HETATM"):
                            rn = line[17:20].strip().upper()
                            res_lines[rn].append(line)
            except Exception: pass
            for rn in residues:
                if rn not in res_lines: continue
                with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as tmp:
                    tmp.writelines(res_lines[rn]); tmp.write("END\n"); tp = tmp.name
                q, _ = detect_pdb_charge(tp)
                try: os.unlink(tp)
                except: pass
                charges[rn] = q
            self._json({"residues": residues, "charges": charges,
                        "known_cofactors": cofs}); return

        if p.startswith("/api/confirm/"):
            d = self._body()
            jid = p.split("/")[-1]
            if not job_decide(jid, d.get("proceed", False)):
                self._json({"error": "No pending warning review for this job."}, 409); return
            self._json({"ok": True}); return

        if p == "/api/run-pipeline":
            d = self._body()
            if not os.path.exists(d.get("input", "")):
                self._json({"error": f"PDB not found: {d.get('input','')}"}); return
            if not d.get("ligand"):
                self._json({"error": "No ligand specified."}); return
            jid = new_job()
            threading.Thread(target=Pipeline(d, jid).run_all, daemon=True).start()
            self._json({"job_id": jid}); return

        if p == "/api/gmx-version":
            self._json({"version": _GMX_VERSION}); return

        if p == "/api/scan-sims":
            d = self._body()
            parent = d.get("dir", "")
            if not os.path.isdir(parent):
                self._json({"error": f"Not a directory: {parent}"}); return
            self._json({"sims": scan_sim_folders(parent)}); return

        if p == "/api/run-multi":
            d = self._body()
            if not d.get("sims"):
                self._json({"error": "No simulations specified."}); return
            jid = new_job()
            threading.Thread(
                target=run_multi_worker, args=(jid, d), daemon=True).start()
            self._json({"job_id": jid}); return

        if p == "/api/prep-files":
            d = self._body()
            if not d.get("sims"):
                self._json({"error": "No simulations specified."}); return
            d["prep_only"] = True
            jid = new_job()
            threading.Thread(
                target=run_multi_worker, args=(jid, d), daemon=True).start()
            self._json({"job_id": jid}); return

        if p == "/api/scan-prepped":
            d = self._body()
            parent = d.get("dir", "")
            if not os.path.isdir(parent):
                self._json({"error": f"Not a directory: {parent}"}); return
            self._json({"sims": scan_prepped_folders(parent)}); return

        if p == "/api/run-here":
            d = self._body()
            if not d.get("sims"):
                self._json({"error": "No simulations specified."}); return
            jid = new_job()
            threading.Thread(
                target=run_here_multi_worker, args=(jid, d), daemon=True).start()
            self._json({"job_id": jid}); return

        if p == "/api/debug-rmsf":
            d    = self._body()
            tpr  = d.get("tpr", "")
            traj = d.get("traj", "")
            grp  = d.get("grp", "Protein")
            outdir = d.get("outdir", "analysis_output")
            os.makedirs(outdir, exist_ok=True)

            result = {"groups": [], "cmd": "", "stdin": "", "output": "",
                      "success": False, "error": ""}

            # Step 1 — list available groups via make_ndx
            try:
                ndx_tmp = os.path.join(outdir, "_debug_tmp.ndx")
                mk = subprocess.Popen(
                    f"gmx make_ndx -f {tpr} -o {ndx_tmp}",
                    shell=True, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                mk_out, mk_err = mk.communicate(input="q\n", timeout=30)
                combined = mk_out + mk_err
                groups = []
                for line in combined.splitlines():
                    m = re.match(r'^\s*(\d+)\s+(\S.*?)\s*:\s*\d+', line)
                    if m:
                        groups.append({"idx": int(m.group(1)), "name": m.group(2).strip()})
                result["groups"] = groups
            except Exception as e:
                result["groups"] = []
                result["error"] = f"make_ndx failed: {e}"

            # Step 2 — build and show the exact rmsf command
            norm = _norm_grp(grp)
            sg   = norm.replace(" ", "_").replace("/", "_")
            xvg  = os.path.join(outdir, f"rmsf_{sg}_debug.xvg")
            cmd  = f"gmx rmsf -s {tpr} -f {traj} -o {xvg} -res"
            stdin_str = f"{norm}\n"
            result["cmd"]   = cmd
            result["stdin"] = stdin_str

            # Step 3 — actually run it and capture everything
            try:
                proc = subprocess.Popen(
                    cmd, shell=True, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                out, err = proc.communicate(input=stdin_str, timeout=120)
                full_output = err + out   # GROMACS writes mostly to stderr
                result["output"] = full_output

                if os.path.exists(xvg) and os.path.getsize(xvg) > 0:
                    result["success"] = True
                else:
                    # Pull the most informative error line
                    err_lines = [l for l in full_output.splitlines()
                                 if re.search(r'error|fatal|no such|cannot|invalid', l, re.I)]
                    result["error"] = err_lines[-1] if err_lines else "XVG not created (see output)"
            except Exception as e:
                result["error"]  = str(e)
                result["output"] = result.get("output", "") + f"\nException: {e}"

            self._json(result); return

        if p == "/api/run-prolif":
            d = self._body()
            jid = new_job()
            threading.Thread(target=_run_prolif_worker, args=(jid, d), daemon=True).start()
            self._json({"job_id": jid}); return

        if p == "/api/run-single-res":
            d = self._body()
            jid = new_job()
            threading.Thread(target=_run_single_res_worker, args=(jid, d), daemon=True).start()
            self._json({"job_id": jid}); return

        if p == "/api/run-analysis":
            d = self._body()
            jid = new_job()
            threading.Thread(target=run_analysis_worker, args=(jid, d), daemon=True).start()
            self._json({"job_id": jid}); return

        if p.startswith("/api/stop/"):
            job_cancel(p.split("/")[-1])
            self._json({"ok": True}); return

        self._send(404, b"Not found")

# ──────────────────────────────────────────
#  ENTRY
# ──────────────────────────────────────────
def main():
    import argparse, webbrowser
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"\n  ╔══════════════════════════════════════════╗")
    print(f"  ║   GROMACS MD Pipeline  ·  Web UI v3      ║")
    print(f"  ╠══════════════════════════════════════════╣")
    print(f"  ║   → {url:<37}║")
    print(f"  ║   Ctrl+C to stop                         ║")
    print(f"  ╚══════════════════════════════════════════╝\n")
    if not args.no_browser:
        threading.Timer(0.7, webbrowser.open, args=[url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped.")

if __name__ == "__main__":
    main()