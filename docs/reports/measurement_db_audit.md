# Measurement DB audit

Generated: `2026-09-21T09:45:35.900868+00:00`
Data root: `/Users/lydia/projects/Benchsight/data/measurement-db`

This report reads benchmark, item, subject, and response tables only. Trace and asset payloads are intentionally excluded.

## Overall

| Collections | Items | Response rows | Subject–benchmark pairs | Eligible pairs (≥80 items) |
|---:|---:|---:|---:|---:|
| 6 | 12,549 | 571,921 | 319 | 289 |

## Collections

| Collection | Response type | Categorical | Items | Subjects | Responses | Pairs | Eligible | Mean | Repeated |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| matharena | mixed | False | 1,755 | 104 | 92,944 | 104 | 81 | 0.6538 | 72,590 |
| mmdocrag | fraction | False | 2,000 | 68 | 342,695 | 68 | 68 | 0.6681 | 208,196 |
| multi_swebench | binary | True | 2,078 | 82 | 57,975 | 82 | 82 | 0.1479 | 1,434 |
| real_webagents | binary | True | 233 | 33 | 4,449 | 33 | 26 | 0.3576 | 690 |
| researchcodebench | binary | True | 212 | 31 | 6,784 | 31 | 31 | 0.3613 | 212 |
| swe_rebench | binary | True | 6,271 | 1 | 67,074 | 1 | 1 | 0.4795 | 60,803 |

## Response scales

Fractional responses are expected for non-categorical and mixed-scale collections; they are not automatically data errors. The initial competition baseline should be evaluated separately on strictly categorical collections before deciding how to use continuous public responses.

| Collection | Scale | Binary rows | Fractional rows | Missing rows |
|---|---|---:|---:|---:|
| matharena | binary for AIME family (per-attempt correct); continuous fraction points/max for rubric comps (USAMO/IMO/IMC/Putnam/Miklos, per-criterion) | 92,861 | 83 | 0 |
| mmdocrag | {0, 1/25, 2/25, ..., 1} - the LLM judge's mean of five 0-5 quality dimensions, divided by 5; 0.0 and 1.0 are both attainable | 16,289 | 326,277 | 129 |
| multi_swebench | {0, 1} | 57,975 | 0 | 0 |
| real_webagents | {0, 1} | 4,449 | 0 | 0 |
| researchcodebench | {0, 1} | 6,784 | 0 | 0 |
| swe_rebench | {0, 1} | 67,074 | 0 | 0 |

## Integrity checks

| Check | Count |
|---|---:|
| Missing response values | 129 |
| Response values outside [0, 1] | 0 |
| Response rows with unknown items | 0 |
| Response rows with unknown subjects | 0 |
| Response/item benchmark mismatches | 0 |

## Missing competition-facing attributes

| Collection | Item content | Item features | Model name | Provider | Harness | Reasoning effort |
|---|---:|---:|---:|---:|---:|---:|
| matharena | 0 | 0 | 53 | 53 | 104 | 73 |
| mmdocrag | 0 | 2000 | 0 | 0 | 68 | 68 |
| multi_swebench | 0 | 0 | 0 | 0 | 1 | 82 |
| real_webagents | 0 | 0 | 0 | 0 | 33 | 33 |
| researchcodebench | 0 | 0 | 0 | 0 | 31 | 31 |
| swe_rebench | 0 | 6271 | 0 | 0 | 0 | 1 |

## Adaptation-eligible pairs

Pairs require at least 80 distinct items. IDs below are public-training identifiers, not hidden competition aliases.

| Collection | Subject ID | Benchmark ID | Distinct items | Responses | Mean response |
|---|---|---|---:|---:|---:|
| matharena | `8d25ec6928c026f0` | `matharena` | 606 | 2,864 | 0.7867 |
| matharena | `f16888e5901dfa31` | `matharena` | 606 | 4,992 | 0.6422 |
| matharena | `12b81cffb01b58b6` | `matharena` | 586 | 2,748 | 0.7806 |
| matharena | `64ef8c71d54e3a1b` | `matharena` | 574 | 2,600 | 0.7623 |
| matharena | `d392d2a03eafcea8` | `matharena` | 574 | 2,736 | 0.7760 |
| matharena | `7a3969c3866ca3a5` | `matharena` | 503 | 2,156 | 0.6438 |
| matharena | `6cc8d9bfcb6e82c6` | `matharena` | 497 | 2,132 | 0.6162 |
| matharena | `1d18c62695a6021c` | `matharena` | 453 | 1,920 | 0.7426 |
| matharena | `183bde19069a9f71` | `matharena` | 443 | 1,840 | 0.7389 |
| matharena | `3d186562153eb2ad` | `matharena` | 441 | 1,908 | 0.7102 |
| matharena | `ad2126ea0e755fa2` | `matharena` | 441 | 1,908 | 0.7007 |
| matharena | `0d1e28cb6e10c106` | `matharena` | 438 | 2,056 | 0.7412 |
| matharena | `24b369609296b6d2` | `matharena` | 438 | 1,896 | 0.5491 |
| matharena | `6fe030e683828d35` | `matharena` | 438 | 2,056 | 0.7330 |
| matharena | `8e59102e29f0ba6b` | `matharena` | 406 | 3,403 | 0.6092 |
| matharena | `05199253af688ad1` | `matharena` | 393 | 1,716 | 0.8339 |
| matharena | `11b5a44047b46e2b` | `matharena` | 393 | 1,874 | 0.7193 |
| matharena | `e32ca7d57e60c7d1` | `matharena` | 393 | 1,876 | 0.8284 |
| matharena | `6778df072cd56c20` | `matharena` | 363 | 1,596 | 0.6861 |
| matharena | `093f6cddec1beeec` | `matharena` | 317 | 1,268 | 0.6462 |
| matharena | `4816ad13a3b28cbc` | `matharena` | 299 | 1,340 | 0.4986 |
| matharena | `1f6fec0844679b7d` | `matharena` | 291 | 1,212 | 0.9422 |
| matharena | `dfff9b0c51c0e9fd` | `matharena` | 285 | 1,247 | 0.7691 |
| matharena | `b81dced82f50cb75` | `matharena` | 275 | 1,100 | 0.7068 |
| matharena | `8413d1f86426bfa2` | `matharena` | 273 | 1,236 | 0.7063 |
| matharena | `ddd4260f05d74b3a` | `matharena` | 273 | 1,236 | 0.6853 |
| matharena | `e570abee597a55d9` | `matharena` | 271 | 1,196 | 0.6881 |
| matharena | `02d252eab5aebf67` | `matharena` | 267 | 1,225 | 0.7208 |
| matharena | `0a78e9e6fd8c8fd6` | `matharena` | 225 | 1,041 | 0.5255 |
| matharena | `1b9ff850a6d41d38` | `matharena` | 225 | 1,044 | 0.3573 |
| matharena | `2a8ebfc3a3af6bdb` | `matharena` | 225 | 1,043 | 0.4247 |
| matharena | `8ec293103710b763` | `matharena` | 225 | 1,044 | 0.5182 |
| matharena | `b7b7db43d8b46865` | `matharena` | 225 | 1,044 | 0.7050 |
| matharena | `da1229b315decf07` | `matharena` | 225 | 1,044 | 0.4559 |
| matharena | `ed39c4e3cf446c48` | `matharena` | 225 | 1,044 | 0.5354 |
| matharena | `702d4a7d0615409b` | `matharena` | 215 | 860 | 0.5413 |
| matharena | `b9d0ce1d510c35cd` | `matharena` | 215 | 860 | 0.4249 |
| matharena | `49c07526c81f3b9a` | `matharena` | 213 | 852 | 0.5751 |
| matharena | `49c30cac00bdfe0c` | `matharena` | 213 | 852 | 0.7746 |
| matharena | `7465742e6851e295` | `matharena` | 213 | 852 | 0.7617 |
| matharena | `9d5206e79f8f1f19` | `matharena` | 213 | 852 | 0.5927 |
| matharena | `f6d6277fb3de52d0` | `matharena` | 213 | 1,836 | 0.6443 |
| matharena | `227332f90adb31b0` | `matharena` | 195 | 924 | 0.6807 |
| matharena | `d5beb654f69fc7cf` | `matharena` | 195 | 924 | 0.6558 |
| matharena | `071a3e6c85b07d74` | `matharena` | 183 | 732 | 0.8128 |
| matharena | `0b66533edbfd7ee1` | `matharena` | 183 | 732 | 0.7760 |
| matharena | `20870b6372bbdadd` | `matharena` | 183 | 732 | 0.7541 |
| matharena | `253569cd72b933a0` | `matharena` | 183 | 732 | 0.6872 |
| matharena | `1714d91097dcf120` | `matharena` | 173 | 692 | 0.5679 |
| matharena | `993c3cfa37520e5a` | `matharena` | 173 | 692 | 0.5506 |
| matharena | `fb0cf3145b3b6207` | `matharena` | 173 | 692 | 0.5116 |
| matharena | `7cf579681ea911b1` | `matharena` | 168 | 672 | 0.6845 |
| matharena | `8ae58e36e3edd837` | `matharena` | 168 | 672 | 0.7351 |
| matharena | `346d22fc33cb972b` | `matharena` | 143 | 572 | 0.6678 |
| matharena | `8cb32a84ce9b5c88` | `matharena` | 143 | 572 | 0.7675 |
| matharena | `68022bc61606313d` | `matharena` | 142 | 563 | 0.9911 |
| matharena | `21478c447325e43c` | `matharena` | 135 | 540 | 0.6463 |
| matharena | `b8a515b32ceb4937` | `matharena` | 134 | 528 | 0.5606 |
| matharena | `bac6defeecac47bd` | `matharena` | 132 | 528 | 0.4167 |
| matharena | `da8c2ccb2cd489b1` | `matharena` | 132 | 528 | 0.3441 |
| matharena | `1c232c47ab9ce586` | `matharena` | 123 | 540 | 0.7981 |
| matharena | `83f01343b5020101` | `matharena` | 123 | 636 | 0.6195 |
| matharena | `c745ad9e074218e1` | `matharena` | 123 | 540 | 0.7556 |
| matharena | `cd1ddfc3e41f70dc` | `matharena` | 123 | 540 | 0.7389 |
| matharena | `47b133464bfa39b0` | `matharena` | 92 | 360 | 0.7000 |
| matharena | `00a8dc6f071b9e12` | `matharena` | 90 | 360 | 0.6889 |
| matharena | `01a33e003337389d` | `matharena` | 90 | 360 | 0.8444 |
| matharena | `181e18e03323a121` | `matharena` | 90 | 360 | 0.4583 |
| matharena | `2b86e655e81529cc` | `matharena` | 90 | 360 | 0.1778 |
| matharena | `2f71d2b1617fcfd4` | `matharena` | 90 | 360 | 0.2278 |
| matharena | `33a42726a129f76c` | `matharena` | 90 | 360 | 0.5000 |
| matharena | `4e8afa719d312a4f` | `matharena` | 90 | 360 | 0.1722 |
| matharena | `555a48b1f683a8e4` | `matharena` | 90 | 360 | 0.4306 |
| matharena | `559bd113a68aae1f` | `matharena` | 90 | 360 | 0.2111 |
| matharena | `56fedd61a96850d7` | `matharena` | 90 | 360 | 0.0972 |
| matharena | `68c86aed89037bce` | `matharena` | 90 | 360 | 0.7056 |
| matharena | `7025aa4fc3432aa3` | `matharena` | 90 | 360 | 0.2833 |
| matharena | `791d18c2abd77c79` | `matharena` | 90 | 360 | 0.4167 |
| matharena | `ab0a3696644f965d` | `matharena` | 90 | 360 | 0.0278 |
| matharena | `b1859e3b6dd44621` | `matharena` | 90 | 360 | 0.2083 |
| matharena | `d5763392205fff76` | `matharena` | 90 | 360 | 0.4278 |
| mmdocrag | `00f6650d983cdc8b` | `mmdocrag` | 2,000 | 4,000 | 0.7942 |
| mmdocrag | `02563a11cc439c01` | `mmdocrag` | 2,000 | 4,000 | 0.7742 |
| mmdocrag | `05772d61c90364a0` | `mmdocrag` | 2,000 | 4,000 | 0.6592 |
| mmdocrag | `0b840a32283e38bc` | `mmdocrag` | 2,000 | 7,999 | 0.7852 |
| mmdocrag | `1ba99d7bfc77bdf7` | `mmdocrag` | 2,000 | 7,992 | 0.7326 |
| mmdocrag | `2a42cf4c586eab0c` | `mmdocrag` | 2,000 | 4,000 | 0.7223 |
| mmdocrag | `2e663d8f22f5a8ea` | `mmdocrag` | 2,000 | 4,000 | 0.7534 |
| mmdocrag | `2ec99af5c6359e30` | `mmdocrag` | 2,000 | 4,000 | 0.7305 |
| mmdocrag | `3b7ff8dae0a232cd` | `mmdocrag` | 2,000 | 4,000 | 0.7260 |
| mmdocrag | `45f6ddbec5ea38aa` | `mmdocrag` | 2,000 | 4,000 | 0.6959 |
| mmdocrag | `50cbacf8db8037c0` | `mmdocrag` | 2,000 | 4,000 | 0.6986 |
| mmdocrag | `563f181242d45ea1` | `mmdocrag` | 2,000 | 7,967 | 0.5832 |
| mmdocrag | `5bcc7c5d5b4602b0` | `mmdocrag` | 2,000 | 4,000 | 0.7878 |
| mmdocrag | `6132a6d2f00daf1a` | `mmdocrag` | 2,000 | 7,998 | 0.7015 |
| mmdocrag | `6842e28b19417e47` | `mmdocrag` | 2,000 | 8,000 | 0.7242 |
| mmdocrag | `6d0880e12b1fcd93` | `mmdocrag` | 2,000 | 7,998 | 0.6481 |
| mmdocrag | `6f05b1b00cca0388` | `mmdocrag` | 2,000 | 7,998 | 0.6812 |
| mmdocrag | `7299112b66af415f` | `mmdocrag` | 2,000 | 4,000 | 0.7306 |
| mmdocrag | `73f13888c23d3f34` | `mmdocrag` | 2,000 | 4,000 | 0.6763 |
| mmdocrag | `7bc3eed814b23142` | `mmdocrag` | 2,000 | 4,000 | 0.7498 |
| mmdocrag | `7d65eb53a8cc7d83` | `mmdocrag` | 2,000 | 4,000 | 0.7275 |
| mmdocrag | `7facc3df28eab6df` | `mmdocrag` | 2,000 | 7,999 | 0.8238 |
| mmdocrag | `887aa841d605d9ed` | `mmdocrag` | 2,000 | 8,000 | 0.6306 |
| mmdocrag | `8a8a59104a846579` | `mmdocrag` | 2,000 | 3,999 | 0.6995 |
| mmdocrag | `8d0f7b00fa1ee7d4` | `mmdocrag` | 2,000 | 3,998 | 0.6209 |
| mmdocrag | `943a3219f5f642a9` | `mmdocrag` | 2,000 | 7,999 | 0.6811 |
| mmdocrag | `9605092c664cd9d1` | `mmdocrag` | 2,000 | 4,000 | 0.7677 |
| mmdocrag | `96098bb6ed439973` | `mmdocrag` | 2,000 | 7,963 | 0.6290 |
| mmdocrag | `97f2da5bc3b55368` | `mmdocrag` | 2,000 | 4,000 | 0.7176 |
| mmdocrag | `9c0918c6cebe31f9` | `mmdocrag` | 2,000 | 8,000 | 0.7105 |
| mmdocrag | `9f1120099dc1d940` | `mmdocrag` | 2,000 | 4,000 | 0.6380 |
| mmdocrag | `9f2b6da23207a778` | `mmdocrag` | 2,000 | 4,000 | 0.7258 |
| mmdocrag | `a0c325c2fb187522` | `mmdocrag` | 2,000 | 8,000 | 0.6612 |
| mmdocrag | `a54e80c202df69de` | `mmdocrag` | 2,000 | 4,000 | 0.0360 |
| mmdocrag | `b06669275cee43f3` | `mmdocrag` | 2,000 | 4,000 | 0.7498 |
| mmdocrag | `b8d2171afab2c063` | `mmdocrag` | 2,000 | 8,000 | 0.7469 |
| mmdocrag | `c68b0b4cebac1009` | `mmdocrag` | 2,000 | 8,000 | 0.7263 |
| mmdocrag | `c7822b5fffaca5ed` | `mmdocrag` | 2,000 | 7,998 | 0.6183 |
| mmdocrag | `cfd5e8cf564e5f43` | `mmdocrag` | 2,000 | 4,000 | 0.7266 |
| mmdocrag | `df5d0083a1d15a83` | `mmdocrag` | 2,000 | 4,000 | 0.3704 |
| mmdocrag | `df981a41948cb0dd` | `mmdocrag` | 2,000 | 4,000 | 0.6712 |
| mmdocrag | `e0b9d6ea70a29061` | `mmdocrag` | 2,000 | 4,000 | 0.4799 |
| mmdocrag | `e414e08afa9a7f89` | `mmdocrag` | 2,000 | 4,000 | 0.7539 |
| mmdocrag | `e4b4ec61717e2e26` | `mmdocrag` | 2,000 | 7,941 | 0.7313 |
| mmdocrag | `e57466a395ae6879` | `mmdocrag` | 2,000 | 7,998 | 0.7091 |
| mmdocrag | `f3c1964f1cdb72be` | `mmdocrag` | 2,000 | 7,999 | 0.7743 |
| mmdocrag | `f7fbe8b6231489cb` | `mmdocrag` | 2,000 | 4,000 | 0.7514 |
| mmdocrag | `fa5687bfa12d4337` | `mmdocrag` | 2,000 | 4,000 | 0.5096 |
| mmdocrag | `03594df58e38f87e` | `mmdocrag` | 1,999 | 3,998 | 0.6395 |
| mmdocrag | `1bd0aa11d48be47b` | `mmdocrag` | 1,999 | 3,998 | 0.4929 |
| mmdocrag | `244b8cc284dd22aa` | `mmdocrag` | 1,999 | 3,998 | 0.6265 |
| mmdocrag | `4c1714009675ac9f` | `mmdocrag` | 1,999 | 3,998 | 0.4744 |
| mmdocrag | `55fdc5e18ebe84af` | `mmdocrag` | 1,999 | 3,998 | 0.5761 |
| mmdocrag | `66c4ad8d059f92bb` | `mmdocrag` | 1,999 | 3,998 | 0.6747 |
| mmdocrag | `784ad8c8c9ae5a64` | `mmdocrag` | 1,999 | 3,998 | 0.4871 |
| mmdocrag | `78c305a8596192ef` | `mmdocrag` | 1,999 | 3,998 | 0.6631 |
| mmdocrag | `8ddb957632e6146b` | `mmdocrag` | 1,999 | 3,998 | 0.7022 |
| mmdocrag | `93aaa277c4b81776` | `mmdocrag` | 1,999 | 3,998 | 0.7053 |
| mmdocrag | `a3e762a25636977b` | `mmdocrag` | 1,999 | 3,998 | 0.7082 |
| mmdocrag | `c62d52764d3ddafe` | `mmdocrag` | 1,999 | 3,998 | 0.4783 |
| mmdocrag | `cff1937ef021c5b6` | `mmdocrag` | 1,999 | 3,998 | 0.4035 |
| mmdocrag | `d1ab289874373f7f` | `mmdocrag` | 1,999 | 3,998 | 0.7178 |
| mmdocrag | `d52f31a8bb7d041c` | `mmdocrag` | 1,999 | 3,998 | 0.7288 |
| mmdocrag | `e38e92acaca170e8` | `mmdocrag` | 1,999 | 3,998 | 0.5004 |
| mmdocrag | `f1c299f63abfe2a1` | `mmdocrag` | 1,999 | 1,999 | 0.6379 |
| mmdocrag | `fb91c581a3ab32b5` | `mmdocrag` | 1,999 | 3,998 | 0.5590 |
| mmdocrag | `9213330abd9929c1` | `mmdocrag` | 1,295 | 2,498 | 0.5930 |
| mmdocrag | `cf1a5aedf5266778` | `mmdocrag` | 1,222 | 2,386 | 0.6718 |
| multi_swebench | `72cff09aa4921232` | `multi_swebench` | 1,455 | 1,509 | 0.0577 |
| multi_swebench | `d7f8f34e5431d46a` | `multi_swebench` | 1,452 | 1,506 | 0.0704 |
| multi_swebench | `861eb5f2bb11cae6` | `multi_swebench` | 1,450 | 1,503 | 0.0665 |
| multi_swebench | `7fb4ac8032107770` | `multi_swebench` | 1,449 | 1,503 | 0.1544 |
| multi_swebench | `9459e87bf47ab79d` | `multi_swebench` | 1,409 | 1,457 | 0.1187 |
| multi_swebench | `370de70a197c04ad` | `multi_swebench` | 1,403 | 1,446 | 0.0595 |
| multi_swebench | `0060b6030d4c2297` | `multi_swebench` | 1,400 | 1,442 | 0.0368 |
| multi_swebench | `d8b21fda77346236` | `multi_swebench` | 1,389 | 1,434 | 0.0488 |
| multi_swebench | `3f2906bbb64dc1a7` | `multi_swebench` | 1,377 | 1,420 | 0.0965 |
| multi_swebench | `44445017f07cd5bb` | `multi_swebench` | 1,342 | 1,385 | 0.0830 |
| multi_swebench | `497710dbee0c39f1` | `multi_swebench` | 1,336 | 1,381 | 0.0384 |
| multi_swebench | `28bd15affa843e2b` | `multi_swebench` | 1,297 | 1,343 | 0.0462 |
| multi_swebench | `d79b3584f7cdf43e` | `multi_swebench` | 1,248 | 1,293 | 0.0588 |
| multi_swebench | `8c80d15675b87985` | `multi_swebench` | 1,239 | 1,286 | 0.0816 |
| multi_swebench | `77fdd84b9bc0ce7f` | `multi_swebench` | 1,223 | 1,265 | 0.0759 |
| multi_swebench | `478e32f5f2e8d435` | `multi_swebench` | 1,216 | 1,260 | 0.0611 |
| multi_swebench | `ff3d82b8c43ed448` | `multi_swebench` | 1,186 | 1,234 | 0.0624 |
| multi_swebench | `dfdf1f03150cbea5` | `multi_swebench` | 1,164 | 1,211 | 0.0834 |
| multi_swebench | `724aee89f8778c84` | `multi_swebench` | 1,163 | 1,205 | 0.1154 |
| multi_swebench | `fd491100aebc6d61` | `multi_swebench` | 1,151 | 1,188 | 0.0699 |
| multi_swebench | `8f6d5a5c51a8db9d` | `multi_swebench` | 1,136 | 1,172 | 0.0785 |
| multi_swebench | `615494f08b332496` | `multi_swebench` | 1,106 | 1,145 | 0.0367 |
| multi_swebench | `3cd24d59a3eb8d36` | `multi_swebench` | 1,081 | 1,120 | 0.0357 |
| multi_swebench | `21783e6753f98050` | `multi_swebench` | 1,075 | 1,099 | 0.1374 |
| multi_swebench | `2f2d9bc6ef80b763` | `multi_swebench` | 1,030 | 1,054 | 0.0474 |
| multi_swebench | `8f12d093d149a8b3` | `multi_swebench` | 1,003 | 1,029 | 0.1263 |
| multi_swebench | `b97ba842627ad593` | `multi_swebench` | 1,002 | 1,032 | 0.0203 |
| multi_swebench | `824ab268396d500f` | `multi_swebench` | 996 | 1,019 | 0.0098 |
| multi_swebench | `684b9d536a71d22f` | `multi_swebench` | 947 | 972 | 0.0484 |
| multi_swebench | `ea550b0c061dd6a8` | `multi_swebench` | 934 | 966 | 0.0435 |
| multi_swebench | `b6de0c0aab96e405` | `multi_swebench` | 870 | 897 | 0.0658 |
| multi_swebench | `b6291b37eb5f3f05` | `multi_swebench` | 789 | 808 | 0.0223 |
| multi_swebench | `cb5bf80d06d64238` | `multi_swebench` | 772 | 792 | 0.0593 |
| multi_swebench | `a1a3bd9bfb400f47` | `multi_swebench` | 670 | 685 | 0.0861 |
| multi_swebench | `b8dc37f628b47076` | `multi_swebench` | 660 | 674 | 0.0608 |
| multi_swebench | `3a75ba40153f3d31` | `multi_swebench` | 609 | 636 | 0.0566 |
| multi_swebench | `207c39f830ba23ba` | `multi_swebench` | 500 | 500 | 0.4580 |
| multi_swebench | `5c145555b04ef5b5` | `multi_swebench` | 500 | 500 | 0.1440 |
| multi_swebench | `85589dd8292f59fc` | `multi_swebench` | 496 | 496 | 0.2802 |
| multi_swebench | `80053c96384b7422` | `multi_swebench` | 495 | 495 | 0.4283 |
| multi_swebench | `86def10d8ae79737` | `multi_swebench` | 495 | 495 | 0.3818 |
| multi_swebench | `a21ee8b4dc43c0b3` | `multi_swebench` | 492 | 492 | 0.4898 |
| multi_swebench | `b875ada3e2ac99a6` | `multi_swebench` | 491 | 491 | 0.3686 |
| multi_swebench | `f7ab33199d54c4fa` | `multi_swebench` | 490 | 490 | 0.4571 |
| multi_swebench | `6d2824c69903ab18` | `multi_swebench` | 489 | 489 | 0.4192 |
| multi_swebench | `95c193154669589b` | `multi_swebench` | 481 | 481 | 0.4636 |
| multi_swebench | `aac580c3888aae09` | `multi_swebench` | 471 | 471 | 0.4926 |
| multi_swebench | `b97c9a910c872ecc` | `multi_swebench` | 470 | 470 | 0.5213 |
| multi_swebench | `822ca968c5445ac2` | `multi_swebench` | 467 | 467 | 0.4518 |
| multi_swebench | `37c35d397d65cbd5` | `multi_swebench` | 460 | 460 | 0.4978 |
| multi_swebench | `2cc455fb34d0a9ad` | `multi_swebench` | 457 | 457 | 0.3042 |
| multi_swebench | `a5e65b13dc82d0c1` | `multi_swebench` | 457 | 457 | 0.5711 |
| multi_swebench | `fdfa78c5313f3f80` | `multi_swebench` | 447 | 447 | 0.4362 |
| multi_swebench | `bbf86ff66c98ae6e` | `multi_swebench` | 441 | 441 | 0.3039 |
| multi_swebench | `ae3fa496735e1e18` | `multi_swebench` | 436 | 436 | 0.2936 |
| multi_swebench | `6af81d85146bcb93` | `multi_swebench` | 414 | 414 | 0.3696 |
| multi_swebench | `4195148f31e2ccbe` | `multi_swebench` | 402 | 402 | 0.3557 |
| multi_swebench | `0f3db4570fff74a1` | `multi_swebench` | 387 | 387 | 0.2636 |
| multi_swebench | `884159882674fe77` | `multi_swebench` | 377 | 377 | 0.2122 |
| multi_swebench | `43b3aa25f1c9ac54` | `multi_swebench` | 373 | 373 | 0.3485 |
| multi_swebench | `918ee3ad929f8490` | `multi_swebench` | 366 | 366 | 0.2568 |
| multi_swebench | `d330a45fdfcd793e` | `multi_swebench` | 365 | 365 | 0.3945 |
| multi_swebench | `1c1d25ff392169fc` | `multi_swebench` | 344 | 344 | 0.0640 |
| multi_swebench | `40a7fdaf49a952d1` | `multi_swebench` | 330 | 330 | 0.4212 |
| multi_swebench | `2b50203030771cd7` | `multi_swebench` | 329 | 329 | 0.3982 |
| multi_swebench | `ca2e13bbf3cae12b` | `multi_swebench` | 328 | 334 | 0.1826 |
| multi_swebench | `404df11a8f0eb225` | `multi_swebench` | 300 | 300 | 0.4133 |
| multi_swebench | `fe9f4154bab89b2f` | `multi_swebench` | 266 | 266 | 0.1617 |
| multi_swebench | `52d2da3dd5e8e892` | `multi_swebench` | 253 | 255 | 0.5098 |
| multi_swebench | `a753a478725d91c7` | `multi_swebench` | 219 | 219 | 0.2009 |
| multi_swebench | `0771fe5228c63bc8` | `multi_swebench` | 210 | 210 | 0.2952 |
| multi_swebench | `90a3f141484f3f29` | `multi_swebench` | 145 | 148 | 0.4122 |
| multi_swebench | `38232d25a0ad0caf` | `multi_swebench` | 128 | 129 | 0.2558 |
| multi_swebench | `025aabe505688d89` | `multi_swebench` | 115 | 115 | 0.1826 |
| multi_swebench | `16efb396e2d5a975` | `multi_swebench` | 110 | 128 | 0.3125 |
| multi_swebench | `24eef64fe5529abd` | `multi_swebench` | 110 | 127 | 0.3386 |
| multi_swebench | `f7db65a17ebdaedd` | `multi_swebench` | 110 | 128 | 0.3906 |
| multi_swebench | `5b7d845b713f0a75` | `multi_swebench` | 109 | 110 | 0.1273 |
| multi_swebench | `d19bacfd3b272831` | `multi_swebench` | 108 | 125 | 0.2800 |
| multi_swebench | `c09fd8e139e97004` | `multi_swebench` | 105 | 114 | 0.4912 |
| multi_swebench | `805299b1004f8f9b` | `multi_swebench` | 94 | 94 | 0.1064 |
| multi_swebench | `0e87ac570be0d836` | `multi_swebench` | 80 | 80 | 0.1250 |
| real_webagents | `b3a53e75aa1066aa` | `real_webagents` | 233 | 233 | 0.6352 |
| real_webagents | `c68b0b4cebac1009` | `real_webagents` | 213 | 213 | 0.6197 |
| real_webagents | `f3c1964f1cdb72be` | `real_webagents` | 199 | 199 | 0.5126 |
| real_webagents | `ab1a57252740ac07` | `real_webagents` | 196 | 196 | 0.5102 |
| real_webagents | `7fcaa05b8c908c9f` | `real_webagents` | 190 | 413 | 0.4334 |
| real_webagents | `6842e28b19417e47` | `real_webagents` | 148 | 148 | 0.2027 |
| real_webagents | `1f3d7abe68c706c0` | `real_webagents` | 112 | 112 | 0.5714 |
| real_webagents | `553639df45642394` | `real_webagents` | 112 | 112 | 0.5982 |
| real_webagents | `55fdc5e18ebe84af` | `real_webagents` | 112 | 112 | 0.0179 |
| real_webagents | `7bc3eed814b23142` | `real_webagents` | 112 | 112 | 0.1964 |
| real_webagents | `82b51084b7e8a3e9` | `real_webagents` | 112 | 112 | 0.4107 |
| real_webagents | `8d0f7b00fa1ee7d4` | `real_webagents` | 112 | 112 | 0.2500 |
| real_webagents | `9605092c664cd9d1` | `real_webagents` | 112 | 112 | 0.1250 |
| real_webagents | `9f1120099dc1d940` | `real_webagents` | 112 | 112 | 0.1071 |
| real_webagents | `a710d3c9478ce52e` | `real_webagents` | 112 | 112 | 0.1607 |
| real_webagents | `aacefbdabb006bb4` | `real_webagents` | 112 | 112 | 0.3482 |
| real_webagents | `b06669275cee43f3` | `real_webagents` | 112 | 112 | 0.0268 |
| real_webagents | `b8d2171afab2c063` | `real_webagents` | 112 | 467 | 0.2719 |
| real_webagents | `c623e58bdf70e751` | `real_webagents` | 112 | 112 | 0.0357 |
| real_webagents | `c83364433ab21674` | `real_webagents` | 112 | 112 | 0.1518 |
| real_webagents | `ecb4549463b6a6ba` | `real_webagents` | 112 | 224 | 0.0804 |
| real_webagents | `f41c6467f37d2cef` | `real_webagents` | 112 | 112 | 0.0982 |
| real_webagents | `9976ea16dd7a56af` | `real_webagents` | 111 | 111 | 0.4595 |
| real_webagents | `e4b4ec61717e2e26` | `real_webagents` | 106 | 106 | 0.6604 |
| real_webagents | `fb756c177643c16c` | `real_webagents` | 91 | 91 | 0.7473 |
| real_webagents | `7dee9bfbe006fb22` | `real_webagents` | 89 | 89 | 0.6180 |
| researchcodebench | `0b840a32283e38bc` | `researchcodebench` | 212 | 212 | 0.4245 |
| researchcodebench | `1ba99d7bfc77bdf7` | `researchcodebench` | 212 | 212 | 0.2311 |
| researchcodebench | `2a0f1dd372d29f18` | `researchcodebench` | 212 | 212 | 0.5849 |
| researchcodebench | `458492ea23d79428` | `researchcodebench` | 212 | 212 | 0.2217 |
| researchcodebench | `50cbacf8db8037c0` | `researchcodebench` | 212 | 212 | 0.4575 |
| researchcodebench | `6842e28b19417e47` | `researchcodebench` | 212 | 212 | 0.2736 |
| researchcodebench | `7bc3eed814b23142` | `researchcodebench` | 212 | 212 | 0.4245 |
| researchcodebench | `7d65eb53a8cc7d83` | `researchcodebench` | 212 | 212 | 0.1981 |
| researchcodebench | `7facc3df28eab6df` | `researchcodebench` | 212 | 212 | 0.5000 |
| researchcodebench | `7fcaa05b8c908c9f` | `researchcodebench` | 212 | 212 | 0.5189 |
| researchcodebench | `887aa841d605d9ed` | `researchcodebench` | 212 | 212 | 0.1840 |
| researchcodebench | `8d0f7b00fa1ee7d4` | `researchcodebench` | 212 | 212 | 0.5236 |
| researchcodebench | `9605092c664cd9d1` | `researchcodebench` | 212 | 212 | 0.4292 |
| researchcodebench | `96098bb6ed439973` | `researchcodebench` | 212 | 212 | 0.3726 |
| researchcodebench | `9f1120099dc1d940` | `researchcodebench` | 212 | 212 | 0.1226 |
| researchcodebench | `a0c325c2fb187522` | `researchcodebench` | 212 | 212 | 0.1509 |
| researchcodebench | `a4d27309c2e425cd` | `researchcodebench` | 212 | 212 | 0.3538 |
| researchcodebench | `a710d3c9478ce52e` | `researchcodebench` | 212 | 212 | 0.4811 |
| researchcodebench | `aacefbdabb006bb4` | `researchcodebench` | 212 | 212 | 0.5943 |
| researchcodebench | `b39902e909e5e2b1` | `researchcodebench` | 212 | 212 | 0.3349 |
| researchcodebench | `b64aeb51ffc92d29` | `researchcodebench` | 212 | 212 | 0.3774 |
| researchcodebench | `b8d2171afab2c063` | `researchcodebench` | 212 | 212 | 0.4104 |
| researchcodebench | `c4b92774167fdb17` | `researchcodebench` | 212 | 212 | 0.3113 |
| researchcodebench | `c68b0b4cebac1009` | `researchcodebench` | 212 | 212 | 0.4858 |
| researchcodebench | `c79ad66af123f967` | `researchcodebench` | 212 | 212 | 0.2500 |
| researchcodebench | `d26303797657ef58` | `researchcodebench` | 212 | 212 | 0.0142 |
| researchcodebench | `df7a8ca73c2af2a9` | `researchcodebench` | 212 | 212 | 0.0802 |
| researchcodebench | `e4b4ec61717e2e26` | `researchcodebench` | 212 | 212 | 0.4528 |
| researchcodebench | `e5fd3821ad3279db` | `researchcodebench` | 212 | 212 | 0.2594 |
| researchcodebench | `ed0e0afb6177a010` | `researchcodebench` | 212 | 212 | 0.3066 |
| researchcodebench | `f3c1964f1cdb72be` | `researchcodebench` | 212 | 424 | 0.6156 |
| swe_rebench | `6f1b00737dec00e4` | `swe_rebench` | 6,271 | 67,074 | 0.4795 |
