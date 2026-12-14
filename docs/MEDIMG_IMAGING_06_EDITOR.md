# MEDIMG-IMAGING-06: local segmentation editing

This independent research editor accepts existing aligned scalar intensity and
integer label volumes. It does not replace the AI candidate evidence editor or
its separate review chain. No solver or clinical approval is implied.

Open the local workbench and choose **Local segmentation editor**. Supply the
local original label volume, aligned intensity volume, explicitly allowed
label IDs, and a cumulative voxel edit budget. Confirm permission and load a
new session. Label IDs must be representable in the original dtype and include
all existing labels; IDs are kept exactly, including uint64 values. The
volume and event budgets are bounded (8 million voxels, 256 events, at most
1 million cumulative brush edits).

A brush is centered at a specified physical LPS point in millimetres and
selects native voxel centers inside a sphere. Only the explicit old label is
changed; other labels remain untouched. The whole physical affine determines
distance, including anisotropic spacing and reflected orientation. The center
must be within native voxel-center support. A boundary-clipped brush is flagged.
The shared center controls all three MPR previews; a positive label can be
highlighted. The panel uses numerical coordinates and buttons, not mouse
drag painting or direct click-to-paint.

Undo and redo store sparse voxel indices and exact previous/new label IDs.
A fresh brush discards the redo stack but retains all previous successful
events in the receipt. The edit budget counts all accepted brush operations,
even undone ones. Failed operations do not alter the session. Switching the
source or edit policy requires loading a new session; removing permission
clears the session. State is local to the Streamlit session, not automatically
persisted. To resume a saved proposal, use the same original labels and edit
policy, enter the proposal path and choose Resume verified proposal. Successful
replay restores the undo and redo stacks exactly. Unsaved work cannot be
recovered after a restart.

Save to a new NPZ file. The file contains native data, spatial metadata, and
an edit receipt. Original files are not overwritten. A zero-net-change
proposal cannot be saved. The receipt pins original and final voxel data,
dtype, and geometry with SHA-256, exact decimal label IDs, edit events and
counts. The editor replays all successful events against the original and
checks output data. This checks reproducibility, not anatomy or identity of
the human reviewer. It is not a signed or tamper-proof audit log; retain the
receipt and input hashes in independent controlled storage if needed.

For headless verification use `eonmedimage label-edit-verify original.npz proposal.npz`,
or select Verify segmentation edit proposal in the workbench. It prints the
verified receipt; it never upgrades the proposal to reviewed status.

Python APIs: LabelSession, replay, save_proposal, verify_proposal and
verify_files in eonmedimage.label_editor. Proposals may be read by the existing
NPZ volume reader, but remain unreviewed until a separate anatomical review.
No real patient data is supplied. Keep original volumes and outputs local.
Tests cover exact physical brushes, reflected anisotropic geometry, uint64,
undo/redo branching, edit budgets, immutable input, tampering, clipping and
non-overwrite. The actual Streamlit runtime is tested separately by CI.
