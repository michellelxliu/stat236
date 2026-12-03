# Stat 236 project — overlapping neuron communities in Llama-3.1-8B

Project root: the running to-do list and the Azure Blob indexes. Other parts live elsewhere:

| Path | What | Where it is kept |
|---|---|---|
| `TODO.md` | Running to-do list | this repo |
| `blob_index/` | Indexes of Azure Blob uploads (URLs without SAS, sizes, MD5s) | this repo |
| `neuron-communities/` | Code | [michellelxliu/neuron-communities](https://github.com/michellelxliu/neuron-communities) (fork of goodfire-ai) |
| `external/arithmetic-wild/` | Upstream reference code | [goodfire-ai/arithmetic-wild](https://github.com/goodfire-ai/arithmetic-wild) |
| `h100_stage/` | Data staged for the H100 box | Azure Blob container `stat236` (not in git) |

New collaborators: start with [`docs/ORIENTATION.md`](docs/ORIENTATION.md) (design choices, work so far, what is open),
then [`docs/OSCARS_WORK.md`](docs/OSCARS_WORK.md) (the mixed-membership results of 2026-11-30 to 12-03 and what is left).

To set up a checkout, clone this repo, then clone the two code repos into the paths above.
