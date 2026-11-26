# full_v1 collaborator agent prompt

Given by Michelle to her collaborator on 2026-11-24 (written by a Claude Code session; recovered verbatim from
that session's history on 2026-11-25), to paste into the collaborator's own coding agent to run their share of the
full_v1 harvest. It contains no credentials; the collaborator SAS link was sent separately. Guide it points to:
`neuron-communities/docs/FULL_RUN.md` (branch `wide-harvest`; run config code commit 3b68b40).

---

You are helping me run my share of a shared data-collection job (Llama-3.1-8B neuron attributions, "full_v1")
for a Stat 236 project with Michelle Liu. Several people run it at once; a work queue in Michelle's Azure Blob
container hands out disjoint chunks, so nobody overlaps. Read the guide first and follow it exactly:
https://github.com/michellelxliu/neuron-communities/blob/wide-harvest/docs/FULL_RUN.md

Setup (on Harvard's Cannon cluster, under my own account):
1. Clone: git clone -b wide-harvest https://github.com/michellelxliu/neuron-communities.git
   Work from the repo root. Pick a work dir on my scratch space with ~25 GB free plus room for in-flight parts
   (e.g. /n/netscratch/<my lab>/Lab/<me>/stat236) and export WORK=<that dir> in every command and job.
2. Ask me for the collaborator link (a SAS URL). Save only the part after "?" in
   ~/.config/stat236-blob/collab.env as STAT236_COLLAB_SAS=..., with the dir at mode 700 and the file at mode 600.
   Never print it, echo it, commit it, or put it in a job script or log. Use
   STAT236_SAS_FILE=~/.config/stat236-blob/collab.env:STAT236_COLLAB_SAS everywhere.
3. Environment and model: run scripts/cannon/setup.sh as a CPU job on the `test` partition, with WORK set and,
   unless I have access to the gated meta-llama repo,
   MODEL_REPO=NousResearch/Meta-Llama-3.1-8B MODEL_REV=1f47e50cdbe801ad8a5174156ec3a0655108fb9f
   (byte-identical weights). It needs uv at ~/.local/bin/uv. It must end with SETUP_OK.
   It writes $WORK/model_path and $WORK/venv.
4. Inputs: $WORK/venv/bin/python scripts/full/fetch_inputs.py --dest $WORK  (must print FETCH_OK, 5.8 GB).
5. Check the run is open: $WORK/venv/bin/python scripts/full/blobq.py get-config. If it says the config is
   not published, stop and tell me; do not publish one yourself.

Run:
- Choose OWNER=<my first name, lowercase> and use the same OWNER for the whole run.
- Submit on gpu_test (fairshare-exempt; max 2 jobs and 8 GPUs per person, 12 h limit), for example two jobs of:
  sbatch -p gpu_test --gres=gpu:4 -c 28 --mem=96G -t 12:00:00 -o logs/full_%j.out \
    --export=ALL,OWNER=<name>,WORK=$WORK,STAT236_SAS_FILE=$HOME/.config/stat236-blob/collab.env:STAT236_COLLAB_SAS \
    --wrap "bash scripts/cannon/full_harvest.sh"
- Confirm each job actually starts and that outputs/full_<jobid>/worker_*.log show chunks finishing
  ("chunk ... done"). Report any pend, failure or stall to me right away.
- When a job ends, resubmit the same command; it continues and takes back my own unfinished chunks.
  Stop when `blobq.py status` shows free 0 and in progress 0.

Rules:
- Write to the Blob container only through scripts/full/ (claims, create-only uploads). Never use azcopy, the
  Azure portal or any other tool to write there: they can overwrite other people's files.
- Don't modify neuron_communities/ (workers refuse to run if the code differs from the run's pinned version).
- If I stop for good, release my unfinished claims: blobq.py release --split S --chunk C --owner <name>.
- Report progress with: $WORK/venv/bin/python scripts/full/blobq.py status -v
