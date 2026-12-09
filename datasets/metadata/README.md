# Released dataset metadata

This metadata is version controlled. The 100 query MP3s are distributed separately
as `AI_gen_audio.zip` in GitHub Releases and extracted to `datasets/AI_gen/audios/`.
Reference audio, NumPy arrays, model weights, runtime caches and the original
SQLite database are excluded.
The data below were exported from the existing local experiment artifacts;
metadata is not a replacement for the original audio or reference models.

| Path | Contents |
|---|---|
| [suno_prompts.md](suno_prompts.md) | Original generation prompts |
| `AI_gen/manifest.csv` | Original generation manifest for 100 query tracks |
| `AI_gen/structure/` | 100 frozen All-In-One JSON annotations |
| `AI_gen/query_cache/segments.csv` | Ordered 1,043 query segment records |
| `AI_gen/query_cache/metadata.json` | Original CLAP query-cache settings and hashes |
| `last_fm/catalog.csv.gz` | 122,877 rows exported from the SQLite `metadata` table, sorted by its six columns; the tag table is not included |
| `last_fm/segments.csv.gz` | 868,823 reference segment rows from the CLAP embedding index, with label, original metadata-chunk path and zero-based row position |
| `last_fm/embeddings/index.csv` | Original reference embedding index; referenced `.npy` files are external |
| `last_fm/{mean_prototype,gmm_diag_prototype,gmm_full_prototype}/` | Original cache index, artist-order and fitting-summary CSV files; model arrays are external |
| `external_artifacts.json` | Relative path, size and SHA-256 for 4,569 existing local query-audio / query-array / CLAP and MuQ reference-array files |
| `checksums.json` | Size and SHA-256 of each shipped metadata payload |

The gzip files are ordinary UTF-8 CSV files compressed with an empty gzip filename
and timestamp zero. The reference segment file follows embedding-index order and
preserves row order within each metadata chunk. Query filenames are flat (`001_v01.mp3`, `001_v02.mp3`, etc.). Runtime paths
and related hashes have been updated; artist/title fields remain in metadata,
and the original prompt document is retained. Original source paths are provenance
fields, not locations that recipients must create.
Reference-model CSVs are audit records, not complete fitted-model caches.

## Prepare query inputs

From the repository root:

```bash
python scripts/reproduce/prepare_metadata.py           # verify metadata only
python scripts/reproduce/prepare_metadata.py --restore # restore manifest + structure
```

Restore writes only `datasets/AI_gen/manifest.csv` and
`datasets/AI_gen/structure/`. It refuses to overwrite conflicting files and does
not populate `datasets/AI_gen/embeddings/`, which must be generated or supplied
as a complete cache. The historical query-cache metadata is audit-only.

Download and extract the query audio as described in the [root README](../../README.md). Its relative
paths and unchanged audio hashes are recorded in `experiments/robustness_v2/manifests/ai_gen_identity.csv`.
Required reference data/model locations are listed in the [root README](../../README.md).
No automatic download URL for the complete original corpus is currently configured.
Catalog preview URLs may have expired or changed.
