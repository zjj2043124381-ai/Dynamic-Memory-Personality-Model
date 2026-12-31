# 第六轮数据审计报告

审计范围是 `D:\codex\six_rounds\r1` 至 `r5` 中的账本、CaSiNo导入、合成纵向夹具、留出摘要和状态文件。只读核查未改动既有实验。

## r1/exp05
- `observed_person_ledger.jsonl` rows=1016, fields=event_root,event_type,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 813, 'holdout': 203}
  - group_key unique=1
## r2/exp05
- `observed_person_grouped_ledger.jsonl` rows=1016, fields=event_root,event_type,group_key,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 993, 'holdout': 23}
  - group_key unique=97
## r3/exp05
- `component_grouped_ledger.jsonl` rows=1016, fields=event_root,event_type,group_key,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 991, 'holdout': 25}
  - group_key unique=97
- `source_grouped_ledger.jsonl` rows=1016, fields=event_root,event_type,group_key,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'holdout': 1016}
  - group_key unique=97
- `speaker_grouped_ledger.jsonl` rows=1016, fields=event_root,event_type,group_key,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 821, 'holdout': 195}
  - group_key unique=97
## r4/exp09
- `component_grouped_ledger.jsonl` rows=1016, fields=event_root,event_type,group_key,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'holdout': 919, 'train': 97}
  - group_key unique=97
- `source_grouped_ledger.jsonl` rows=1016, fields=event_root,event_type,group_key,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 1016}
  - group_key unique=97
- `speaker_grouped_ledger.jsonl` rows=1016, fields=event_root,event_type,group_key,label_status,ledger_id,paired_future_status,parent_id,person_ids,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 811, 'holdout': 205}
  - group_key unique=97
## r5/exp07
- `observed_component_holdout.jsonl` rows=1016, fields=decision_id,dialogue_id,event_index,event_root,event_ts,features,label,ledger_id,paired_future_status,parent_id,person_ids,provenance,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 826, 'holdout': 190}
  - group_key unique=1
- `observed_source_holdout.jsonl` rows=1016, fields=decision_id,dialogue_id,event_index,event_root,event_ts,features,label,ledger_id,paired_future_status,parent_id,person_ids,provenance,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'holdout': 1016}
  - group_key unique=1
- `observed_speaker_holdout.jsonl` rows=1016, fields=decision_id,dialogue_id,event_index,event_root,event_ts,features,label,ledger_id,paired_future_status,parent_id,person_ids,provenance,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 793, 'holdout': 223}
  - group_key unique=1
- `observed_time_holdout.jsonl` rows=1016, fields=decision_id,dialogue_id,event_index,event_root,event_ts,features,label,ledger_id,paired_future_status,parent_id,person_ids,provenance,source,source_archive_sha256,split,split_group,split_scheme,version,withdrawn
  - person_ids unique=840, duplicate references=1192, event_root null=0, parent_id null=1016, source unique=1, version unique=1, withdrawn values={False: 1016}, splits={'train': 832, 'holdout': 184}
  - group_key unique=1
- `synthetic_longitudinal.jsonl` rows=576, fields=event_index,event_root,event_ts,ledger_id,parent_id,person_ids,source,source_archive_sha256,synthetic,version,withdrawn
  - person_ids unique=48, duplicate references=528, event_root null=0, parent_id null=48, source unique=2, version unique=1, withdrawn values={False: 576}, splits={None: 576}
  - group_key unique=1

## 一致性结论
- 所有CaSiNo账本均为对话/归档级观察数据，`person_ids`不能证明纵向真实身份，`paired_future`应为 `BLOCKED`，身份和撤回应保持 `PARTIAL/BLOCKED`。
- r3/r4/r5 的 source 分组只有单一 archive source，source holdout 退化，不能称跨来源泛化。
- 行级随机切分的 person overlap 负对照已被报告为约171至174，证明会泄漏身份。
- 观察账本大多 `parent_id=null`、`withdrawn=false`、单一版本，不能支持撤回后派生缓存、工具轨迹或参数回流审计。
- 合成纵向夹具包含事件谱系字段，但仍是生成数据，不能替代真人纵向因果或人格证据。
- schema异常测试和状态降级已在r4/r5改进，但真实服务、并发写入、Rust编译和外部真人留出仍 `BLOCKED`。
- 本报告未把任何一项合成结果升级为 `PASS`。
