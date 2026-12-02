# Baker PACE run — 2026-12-01

Workspace: /storage/ice1/1/7/sagarwal625/human-alignment-baker/repo

Upstream base h/navon-experiment at 2ff305c; local branch experiment/baker-global-local. Files transferred directly; no GitHub commit/push. Installed the existing locked environment using uv and Python 3.12.16, TensorFlow 2.20.0. Account coc, QOS coc-ice.

Preparation 7466069 caught identical elephant25/elephant29 silhouettes and stopped. Dependent pilot 7466072 was canceled without inference. Corrected preparation 7466091 deduplicates before splitting; Base pilot 7466092 depends on its success.

Six tests passed on PACE: scoring, leakage, bootstrap/category weighting, cache order, contour preservation, shared rendering scale. Full evaluation is gated on image audit and successful Base pilot. Logs: outputs/baker/logs. Data: outputs/baker/data. Pilot: outputs/baker/pilot.

## Submitted final run

Audited Base pilot: **7469314**. Full six-checkpoint run: **7469315**, dependency
afterok:7469314 plus a numerical gate requiring intact pilot accuracy above 1/9
for both families. Both were pending at submission; GPU inference has not yet
been verified. The generic GPU request excludes the two AMD MI210 nodes in coc-gpu.
Earlier pending pilot 7466092 was canceled before inference because the source
overlap audit changed the manifests. Preparation 7466091 completed successfully.

The normalized-mask audit compares 128-pixel masks including horizontal reflection
at IoU >=0.97, before alignment inference. It conservatively excludes bear1,
elephant26, and wolf4 in addition to the exact duplicate elephant29 removed during
preparation. Reference sources take priority over pilot, then final; lower numeric
IDs break ties. This leaves 89 references, 44 pilot sources, 223 final sources;
221 pilot images and 758 final images. See source_audit.json on PACE.

All nine visual sheets were inspected at 224-pixel rendering. Serrations are visible
and coarse shapes remain recognizable. Some thin appendages/whiskers are affected;
the published global manipulation is weak for some symmetric/front-facing objects.
These are not severity-matched perturbations or human-validated stimuli. No pure
local/global mechanism or human-agreement claim follows from the contrast alone.

Frozen manifests: outputs/baker/data/manifest_pilot_audited.json and
outputs/baker/data/manifest_final_audited.json. The visual_audit.json record pins
both hashes. Final output: outputs/baker/final-20261201/analysis_pre_logits/.
Pilot output: outputs/baker/pilot_audited/.
Full log: outputs/baker/logs/slurm-7469315.out.
Pilot log: outputs/baker/logs/pilot-7469314.out.

Monitor:

```bash
ssh ice 'squeue -j 7469314,7469315'
ssh ice 'sacct -j 7469314,7469315 --format=JobID,State,ExitCode,Elapsed'
ssh ice 'tail -40 /storage/ice1/1/7/sagarwal625/human-alignment-baker/repo/outputs/baker/logs/slurm-7469315.out'
```

No commits or GitHub pushes were made. Submitted scripts are archived under
experiments/run_baker_prepare.sbatch and experiments/run_baker_pilot.sbatch;
run_baker.sbatch is the full-run script. Model archives and generated data stay
in ignored models/ and outputs/ directories on PACE.

## Queue move

Jobs 7469314 and 7469315 were moved in place to ice-gpu, retaining account coc and QoS coc-ice. AMD nodes are excluded. Verified pilot pending for Priority, not QOSGrpGRES; full run retains afterok:7469314. No start estimate was available. No duplicate jobs submitted.

CPU route: pilot 7473251 submitted on coc-cpu/ice-cpu after CPU benchmark estimated ~7m DINO and <1m SigLIP for the audited pilot dataset; GPU jobs 7469314/7469315 canceled. Pilot uses 8 CPUs and 32 GB and applies the intact accuracy > 1/9 gate.

## Completed results (2026-12-02)

CPU pilot 7473251 completed in 6m12s; both Base checkpoints passed the >1/9 intact accuracy gate. Full CPU job 7473289 completed successfully in 53m38s. All six official checkpoints were evaluated with pre_logits. Final audited set: 223 sources, 9 categories, 89 separate intact silhouette references.

Category-balanced accuracy and AligNet minus UnAligNet paired source-bootstrap contrasts (5,000 draws):

| Family | Measure | Base | UnAligNet | AligNet | AligNet − UnAligNet (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| DINO | Intact accuracy | 80.3% | 85.2% | 89.2% | +4.0 pp [0.4, 7.6] |
| DINO | Global-disrupted accuracy | 78.1% | 81.6% | 83.9% | +2.3 pp [−2.1, 6.7] |
| DINO | Local-disrupted accuracy | 42.1% | 26.7% | 30.7% | +4.0 pp [−0.4, 8.9] |
| DINO | Global cost | 2.2 pp | 3.7 pp | 5.4 pp | +1.7 pp [−2.9, 6.6] |
| DINO | Local cost | 38.3 pp | 58.6 pp | 58.5 pp | −0.0 pp [−5.8, 5.7] |
| SigLIP | Intact accuracy | 93.2% | 92.4% | 92.3% | −0.0 pp [−2.3, 2.2] |
| SigLIP | Global-disrupted accuracy | 88.3% | 87.0% | 87.9% | +0.9 pp [−2.7, 4.5] |
| SigLIP | Local-disrupted accuracy | 57.9% | 42.6% | 48.9% | +6.3 pp [1.8, 10.7] |
| SigLIP | Global cost | 4.9 pp | 5.4 pp | 4.4 pp | −0.9 pp [−4.6, 2.7] |
| SigLIP | Local cost | 35.4 pp | 49.8 pp | 43.5 pp | −6.3 pp [−11.2, −1.4] |

The new contour-perturbation condition reduced accuracy much more than the published Frankenstein condition for both families. SigLIP AligNet retained more accuracy on the contour condition than UnAligNet, with lower local cost and a paired interval excluding zero. DINO showed a similar accuracy direction but its interval included zero. There is no consistent evidence that alignment increased sensitivity to global disruption; the DINO global-cost contrast is uncertain and SigLIP trends in the opposite direction.

Embedding distances increased for both manipulations in AligNet, especially for local contour perturbation. These geometry shifts are not equivalent to recognition accuracy. The source bootstrap is conditional on fixed images, reference exemplars, categories, and checkpoints; intervals are exploratory and have no multiplicity correction. Stimuli are silhouettes, local contour parameters are newly chosen, global perturbation strength is not matched to them, and there are no human responses. Interpret this as a Baker-inspired model comparison, not an exact replication or a claim of human-like shape processing.

Full report and source metrics were retrieved to the local ignored audit folder `outputs/baker/pace-audit/`. PACE outputs remain under `outputs/baker/full-cpu-7473289/analysis_pre_logits/`. Both jobs completed with exit code 0.
