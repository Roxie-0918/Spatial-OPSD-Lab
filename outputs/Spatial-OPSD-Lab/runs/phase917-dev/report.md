# Phase 9.17　首回答位置拟合诊断

同一裁图教师、相同训练对和更新顺序。route 组输入移动指令，reader 组训练输入程序行列，predicted 使用冻结基座先前输出的行列。

表 1　首 token 两图正确组数。训练 120 对，开发 48 组。匹配按训练单图 240 张计。

|模型与输入|两图|三图|教师匹配|平均 KL|
|---|---:|---:|---:|---:|
|base_train-route|4|—|39|11.607|
|base_train-reader|53|—|130|5.988|
|base_dev-route|1|1|—|—|
|base_dev-reader|25|24|—|—|
|base_dev-predicted|20|19|—|—|
|T3-913_train-route|3|—|45|10.92|
|T3-913_dev-route|1|0|—|—|
|T3-916_train-route|4|—|51|10.885|
|T3-916_dev-route|1|0|—|—|
|T3-917_train-route|3|—|43|10.919|
|T3-917_dev-route|1|1|—|—|
|reader-913_train-reader|55|—|140|5.409|
|reader-913_dev-reader|25|25|—|—|
|reader-913_dev-predicted|19|19|—|—|
|reader-916_train-reader|55|—|140|5.378|
|reader-916_dev-reader|25|25|—|—|
|reader-916_dev-predicted|19|19|—|—|
|reader-917_train-reader|56|—|140|5.423|
|reader-917_dev-reader|25|25|—|—|
|reader-917_dev-predicted|19|19|—|—|

表 2　开发集学生减同输入基座的两图差值和配对区间，单位为百分点。

|输入|差值|95% 区间|
|---|---:|---:|
|dev-route|0.0|[-2.08, 2.08]|
|dev-reader|0.0|[-9.03, 9.03]|
|dev-predicted|-2.08|[-8.33, 4.17]|

不要求 EOS。开发集复用 9.15，预测坐标无法解析计错。坐标读数是独立诊断，推理阶段仍需转交坐标。
