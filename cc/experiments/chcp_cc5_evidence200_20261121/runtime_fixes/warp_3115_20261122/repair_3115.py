"""Recover the sole CC_5 preparation failure within the original warp tolerance."""
import argparse
from datetime import datetime
import fcntl
from pathlib import Path
import shutil
import sys

import numpy as np


def main(run):
    sys.path.insert(0,str(run/"code"))
    import cc5_evidence200 as workflow

    audit = Path(__file__).resolve().parent
    with (run/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config,binding=workflow.protocol(run)
        assert len(config["subjects"])==200 and "3115" not in config["reused_source_subjects"]
        assert not (run/"inputs_verified.json").exists()
        existing=sorted((run/"inputs").glob("*/complete.json"))
        assert {p.parent.name for p in existing}==set(config["subjects"])-{"3115"}
        assert all(workflow.read(p)["binding"]==binding for p in existing)
        error=run/"preparation_errors.json"
        assert set(workflow.read(error))=={"3115"}
        archive=audit/"before"
        archive.mkdir(exist_ok=True)
        for f in (run/"launch.json",run/"workflow_status.json",error):
            if not (archive/f.name).exists():
                shutil.copy2(f,archive/f.name)
        _,_,_,records=workflow.source_cohort()
        OriginalWarp=workflow.af.BatchFslWarp
        diagnostics=[]
        mni=workflow.af.RAW/"3115"/"MNINonLinear"
        pull=mni/"xfms/acpc_dc2standard.nii.gz"

        class ExtendedWarp(OriginalWarp):
            def __init__(self, pull_field, initial_inverse_field):
                assert Path(pull_field)==pull
                super().__init__(pull_field,initial_inverse_field,max_iterations=96)
                assert self.tolerance==1e-5

            def transform(self, points):
                mapped=super().transform(points)
                disp,_=self.sample(self.field,self.inv_affine,mapped)
                error=np.linalg.norm(mapped+disp-points,axis=1)
                linear=np.linspace(0,len(points)-1,min(len(points),256),dtype=int)
                worst=np.argsort(error)[-128:]
                selection=np.unique(np.r_[linear,worst])
                fsl=workflow.af.validate_direct_warp("3115",points[selection],mapped[selection],pull,mni)
                diagnostics.append(dict(tolerance_mm=self.tolerance,
                    independent_fsl_points=len(selection),independent_fsl_max_mm=fsl,**self.stats))
                return mapped

        workflow.af.BatchFslWarp=ExtendedWarp
        try:
            case=workflow.prepare_one(run,"3115",binding,records["3115"],False)
        finally:
            workflow.af.BatchFslWarp=OriginalWarp
        tracker=workflow.read(run/"tracking/subjects/3115/tracking_complete.json")
        assert len(diagnostics)==1 and diagnostics[0]["points"]==25*tracker["bundles"]["CC_5"]["count"]
        assert diagnostics[0]["max_pull_residual_mm"]<=1e-5
        assert diagnostics[0]["independent_fsl_max_mm"]<=.001
        inputs=run/"inputs/3115/features.npz"
        assert case["sha256"]==workflow.digest(inputs)
        workflow.save(audit/"repair_validation.json",dict(passed=True,subject="3115",
            original_workflow_sha256=workflow.digest(run/"code/cc5_evidence200.py"),
            binding=binding, repair_file_sha256=workflow.digest(Path(__file__)),
            case=case, warp=diagnostics[0],completed=str(datetime.now())))
        error.replace(archive/"preparation_errors_at_failure.json")
        print(workflow.read(audit/"repair_validation.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    main(p.parse_args().run)
