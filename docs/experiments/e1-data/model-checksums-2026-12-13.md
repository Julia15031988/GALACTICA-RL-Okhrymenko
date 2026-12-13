# Checksums of the existing models

- **Date:** 2026-12-13
- **Commit:** `92be3d1e76454149838a721bb5f784529af0fe05`
- **Scope:** the 32 model archives under `models/` (E1 outputs excluded).
  Files were only read. No model was loaded, trained or evaluated.

## Result

| Earlier record | Covers | Match | Mismatch | No record |
|---|---|---|---|---|
| hashes tracked in Git | 4 | 4 | 0 | 28 |
| snapshot of 2026-12-08 23:41 | 32 | 32 | 0 | 0 |
| snapshot of 2026-12-13 12:01 | 32 | 32 | 0 | 0 |
| snapshot of 2026-12-13 12:41 | 32 | 32 | 0 | 0 |

## What this shows and what it does not

- A match shows that a file is unchanged since that record was made, not since
  the model was trained. The model files are dated 2026-11-07 to 2026-11-21 and
  no checksum from that time was found.
- The snapshots are not tracked in Git. They were read from temporary folders of
  earlier work sessions; their dates are file modification times. Their values
  are copied to the CSV file so that they are not lost.
- Only the hashes tracked in Git (`tests/test_ppo_v4_compatibility.py`,
  `src/galactica/evaluation/e1_evaluation.py`) are durable records. For the
  other models the earliest record found is the snapshot of 2026-12-08.

All values are in [model-checksums-2026-12-13.csv](model-checksums-2026-12-13.csv).

## Models

| Model | SHA-256 on 2026-12-13 | Snapshot 2026-12-08 | Git record |
|---|---|---|---|
| `models/checkpoints_v4/ppo_v4_static_3asteroids_311056_steps.zip` | `0c48922e4e2120e1f2a2c5d4fdee92ec86f0fe135022e72b0c33b912796c3369` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_321056_steps.zip` | `6157e4cbd8f678a1ea3667a153b8beaea89393ae522dc5919ad7974dc5653305` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_331056_steps.zip` | `16852b3ce471f13f0d1a08a3e2105c4c46a3c7adc979665fd5abfa0e843978e0` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_341056_steps.zip` | `97574a76fad2961ed4f6d30ae1a0897b0d5107c9d02821f25ea7602ca2519d2b` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_351056_steps.zip` | `92848084102755f2714a82d58fa5c76b851d772950edf46aefc9bdb80ae248a0` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_361056_steps.zip` | `c7303eadcc7a8b7c41e103a06b52bc90d764fb5e5423bef708206fd116b7bbf5` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_371056_steps.zip` | `54f35ad6628db8b7dc65ddff88cd6eba83af05f0d2e55fe78ad493f3398f90d3` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_381056_steps.zip` | `a19397d25014cda3da1ca6303d8a1b9015fdf2c9a6a87574c105bc5832bddc24` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_391056_steps.zip` | `54e5bc869e9edf2325f4c83473d51bf7ccb5a8be03158b19905c4a8659f0223e` | match | no record |
| `models/checkpoints_v4/ppo_v4_static_3asteroids_401056_steps.zip` | `48921af3eae0d7f6da37b41fb4dfb442235c4b0043163689fd6ecd31564f874b` | match | no record |
| `models/ppo_empty_100k.zip` | `8d96190da77e9f8b44b33073f02694d2047f566f56accdd39bd51855f3453255` | match | no record |
| `models/ppo_galactica_100k.zip` | `6c83dd785449f34434138a6cdce3f4e9a72a0c2eafd1af7d90ad6051d5a98257` | match | no record |
| `models/ppo_galactica_shaped_100k.zip` | `50faddd1cadadc0dec21a4b80956eb40245a17d6e27b5c82d75ead77f1ddf681` | match | no record |
| `models/ppo_galactica_test.zip` | `53e3becd853e4ebc07dabda1c457f27aac30de68284dd04c702748366e58936f` | match | no record |
| `models/ppo_one_asteroid_100k.zip` | `2eb4c41e0c47fd46e6d335e0d37368f6a1a67abccd35c3d57c16389d17c348cf` | match | no record |
| `models/ppo_random_asteroid_100k.zip` | `8964cf0fec86d6928159768f5dbc5d219a2cad81a20b29557f06a867f5d430e4` | match | no record |
| `models/ppo_v22_docking_100k.zip` | `8aa5d68f6b66e44402323c952f4540b50e94e56fb21bf8e19aa2db27a9eeed5d` | match | no record |
| `models/ppo_v22_docking_checkpoint_100000_steps.zip` | `f1015f1d9d85a352d868a70dcdcd961f54632d122267cc59701d1aa949e5cf62` | match | no record |
| `models/ppo_v22_docking_checkpoint_25000_steps.zip` | `5859acada75a4369d2ec1686a9a0378115893c3adcc0986a360df01d068b563d` | match | no record |
| `models/ppo_v22_docking_checkpoint_50000_steps.zip` | `7efb7daf46fa8d63cf3bb3132505bc249d41b89920ed42e7b8d9b9b55767a803` | match | no record |
| `models/ppo_v22_docking_checkpoint_75000_steps.zip` | `ff29f0945a146981ae6d0399eea23a7b68ad47e4609744ec9aad7d8ddade30c0` | match | no record |
| `models/ppo_v2_empty_100k.zip` | `461639290552508dd2828f0a836b8de1ac067d335dc680c09cc730a88b2300db` | match | no record |
| `models/ppo_v2_empty_checkpoint_100000_steps.zip` | `1eca2fd913a0a60c6628edb35a4d5b4bcc6c4751600741c5880d1c75dee8c201` | match | no record |
| `models/ppo_v2_empty_checkpoint_25000_steps.zip` | `55f36571c121054c506fce6b08c103f5580139be1a78b57f42dd1e2a4ce667c3` | match | no record |
| `models/ppo_v2_empty_checkpoint_50000_steps.zip` | `a4076cab05c91dfa3210e68fc12f8d7ded9ec30f71e57e135beb0416dc8b1963` | match | no record |
| `models/ppo_v2_empty_checkpoint_75000_steps.zip` | `350d7c863936e86eadef48f1957c4c8e5851b99bdab35acf936773d431ede7e9` | match | no record |
| `models/ppo_v31_random_300k.zip` | `035a51582b1a54a658b5e63df6f5964b5283c9433f8a42c5cabe79c83c6fe0a7` | match | match |
| `models/ppo_v32_shaping_300k.zip` | `d885df8a2ddc087fea8e0f7584c6f10ea9be66e351bd30cff4dcfe30b9bdae5a` | match | match |
| `models/ppo_v3_control_300k.zip` | `032f0b141bf5bc1dcfd360b89a788bbacc30b91d9fb0a45b2684dfe7801ae322` | match | no record |
| `models/ppo_v3_hierarchical_100k.zip` | `f7bd1d48db3a9374866bcbda8c3bebf423aebfc08cb48038e8090a849c311919` | match | no record |
| `models/ppo_v41_danger_3asteroids.zip` | `ff3ac37991bbca4bcd7aea434062d89f0896a08ae9d1b66462eeaec0a0ac3d73` | match | match |
| `models/ppo_v4_static_3asteroids.zip` | `12d952bf25c4ce43589f75a18eb6ab4d6c65d4d2136e9d8d5d57ac20616b3274` | match | match |
