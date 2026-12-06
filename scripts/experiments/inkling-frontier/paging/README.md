# Approximate paging lane

The experiment applies [P6.patch](P6.patch) to backend revision `fa6b65e4c331480aabc2267b7beb6e82145be6eb`, the Mei 0.27.0 pin. All new code and trials are local and opt-in. The cold budget stays at 24 and the named model still uses its existing profile. The campaign's independent P5 gather result did not meet its timing screen, so this patch uses the pinned release's tiled path.

## P6. Independent outward int8 bounds

Each retained host summary holds signed lower and upper codes plus one Float32 scale per page. The encoder rounds each endpoint outward and verifies the decoded endpoint using Float32 arithmetic. If its range cannot be represented, it keeps the original Float bounds. The scorer retains the existing GQA grouping, per-query normalization and lower-page-ID tie break. Outward bounds can change ordering even when every component is conservative.

At eight 128-channel KV heads, float endpoint payload is 8,192 B per page per visit. Int8 endpoint payload including scale is 2,052 B. This is a 74.95% payload reduction. The construction temporarily retains both Float arrays (8,192 B) and the two code arrays with scale (2,052 B). The indexed byte diagnostic adds the Swift struct stride. Allocator overhead and MLX reduction temporaries are outside that count. Native K/V, spill bytes and decode read geometry remain constant by design.

## P7. Four leader mapping

The installed model configuration executes global visits 5, 11, 17, 23, 29, 35, 41 and 47. Visits 11, 23 and 35 reuse physical layer 11. Visits 17, 29 and 41 reuse physical layer 17. The mapping keeps 5 and 47 independent and uses the first visit of each repeated global layer as its leader. The numeric replay scores the follower's own query against the leader's summaries at identical page offsets. Its independent int8 control uses the follower's summaries. Matching layer weights do not establish that the leader's bounds enclose the follower's keys. Sharing the live index would require request-local ownership and fork-safe publication of complete pages. The replay aliases no K/V, convolution state or runtime index.

## P8 and P9. Asymmetric far pages

The reference compares four controls on a captured native page: native, rotated Q4 keys alone, Q4 values alone, and the two together. Rotation is the orthonormal 128-channel Walsh–Hadamard transform and applies to both keys and queries. P9 uses the existing Q4-to-U3 value codec and expands back into Q4 blocks. The U3 mode holds native keys fixed. Page-local attention output RMSE is a component diagnostic. It excludes relative-position terms, sinks, other pages and output projection. Teacher-forced model KL and answer grades require separate runs.

For the B0 geometry, a native page is 4 MiB per visit. Q4 values with native keys project to 2,686,976 B per far page. U3 values with native keys project to 2,506,752 B per far page. The [ledger](geometry-result.json) includes protected native pages, tail, selected reads and both packed-input and expanded-native output scratch for four far slots. These are geometry estimates before headers and allocator overhead. The patch uses the release reader and writer. Live codec savings would require a versioned reader/writer, fail-closed validation of format and payload, and a measured expansion path. A compressed path needs its own parity and performance checks.

## P10. Context ladder

The 64K, 128K and 256K entries model capacity only. The live ladder depends on a standalone quality and resource qualification at 49K first, with independent retrieval dossiers, coding tasks, tool workflows, teacher-forced KL and reversed-order performance runs. Shared leaders can alter the selected pages, so the combination requires a joint test.

## Reproduce

From the campaign root:

```bash
lane=mei/scripts/experiments/inkling-frontier/paging
py="$HOME/projects/local-model-bench/.venv/bin/python"
"$py" -B -m unittest discover -s "$lane" -v
bash "$lane/scalar.sh"
bash "$lane/prepare.sh"
python3 -B "$lane/../exclusive_host.py" python3 -B "$lane/deadline.py" 2700 bash "$lane/build.sh"
bash "$lane/try-live.sh" int8
bash "$lane/try-live.sh" capture
"$py" -B "$lane/replay.py" paging-private/capture/numeric /Volumes/Expansion/mei-inkling-custom/pulled-q4/config.json --fact-page 3 --fact-page 4
python3 -B "$lane/make_ledger.py" /Volumes/Expansion/mei-inkling-custom/pulled-q4/config.json "$lane/../control.json"
```

[paired-holdout.sh](paired-holdout.sh) compares the historical frozen dossiers and workflows against fresh 24-page release runs in alternating arm order. It retains the one-sided paired bound and dossier sensitivity from the existing grader. Run it only for a survivor of the smoke screen.

The smoke uses 36K and 49K and compares to the campaign's released 24-page control. Capture uses the 36K boundary fixture in an independent float process. It saves the first selectable query, all eligible summaries and native page 1 for each global visit, then checks the reproducibility of the host float scores/rank before comparing candidates. Capture incurs extra raw reads and writes. Keep it separate from timing. All raw traces stay in the campaign's private scratch directory.

### Versioned far-page file screen (P9 component)

`page_packet.py` stores one bound far page per research file. It keeps native key bytes and compares native, Q4_0 and U3 values. The reader checks the version, scalar type, visit, request binding, logical page, exact size and SHA-256 before expansion. It rejects invalid records; the caller must use fresh prefill, never synthesize missing rows. This is **not** a new Mei cache format and SHA-256 here is an integrity check, not an access-control mechanism. `test_page_packet.py` independently checks packed bytes and expanded values against the scalar codec, including zero and both native formats. After numeric capture, run `file_trial.py CAPTURE RESULT.json` with the benchmark Python. Its warm file reads count actual record bytes, not physical SSD traffic; only a serving trial can measure end-to-end costs and quality.

After a passing paired holdout, run `exclusive_host.py` with the benchmark Python and `index_timing.py CAMPAIGN NEW_OUTPUT`. It uses the same candidate executable in float/int8 then int8/float order, five measured warm repeats per arm and length in each pair. The fixed-output comparisons, actual index byte reduction and worst paired warm time ratio must clear their independent limits. Passing the screen alone does not establish model KL, release-package eligibility or a higher context cap.

`after-smoke.sh` runs the authenticated far-file replay independently, then carries a surviving int8 smoke through the paired holdout and balanced timing under the same exclusive host guard. Run it after the smoke/capture producers exit. It refuses to overwrite an earlier follow-up and never changes shipping policy, even if both gates pass.

After the int8 smoke passes, `exclusive_host.py bash kl-trial.sh NEW_DIR` measures teacher-forced `KL(float || int8)` with the P6 library, without changing the measured server. It authenticates and re-tokenizes the B0 prompts, consumes the same explicit answer suffix in both modes, and checks every visit offset and full-vocabulary row. The report retains per-position KL, worst position and top-1 changes. This short two-history assay does not replace the independently formatted held-out retrieval suite.
