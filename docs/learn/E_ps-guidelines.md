---
nocite: "[@Austin2011-sk; @Haukoos2015-me]"
---

# 付録 E. 傾向スコア解析の指針

傾向スコアマッチング（[第 5 章](05_propensity-score-matching.md)）と IPTW（inverse probability of treatment weighting、治療の逆確率による重み付け。[第 6 章](06_iptw.md)）は、臨床研究でよく使われます。その一方で、使い方や報告の仕方に誤りが多いことが、何度も指摘されてきました。そこで、方法論の研究者や医学雑誌の編集者が、指針や提言を出しています。

[付録 B](B_reporting-guidelines.md) の CONSORT や STROBE のような、EQUATOR Network に載った公式の報告ガイドラインは、傾向スコアにはまだありません [@Zakrison2018-ya]。それでも、指針どうしの勧めはほぼ共通です。この付録では、主な指針を集め、共通する勧めを研究の段階ごとに並べます。理屈は各章で説明しているので、ここでは要点とリンクだけを示します。

[← 目次](index.md) · [← 付録 D](D_tidy-data.md) · [第 5 章](05_propensity-score-matching.md) · [第 6 章](06_iptw.md) · [第 7 章](07_assumptions-sensitivity.md)

## E.1 主な指針 {#sources}

| 文献 | 種類 | 主な内容 |
|------|------|----------|
| Austin ら（Neurology 2021）[@Austin2021-im] | 臨床家向けの総説 | 設計と解析のチェックリスト、報告のチェックリスト。マッチングと IPTW を中心に説明 |
| Austin と Stuart（Stat Med 2015）[@Austin2015-bw] | 方法論の総説 | IPTW の実践の勧め。重みの確かめ方、バランスの確かめ方、分散の推定 |
| Austin（Stat Med 2009）[@Austin2009-oz] | 方法論の論文 | マッチ後のバランスの確かめ方。標準化差、分散比、分布の図 |
| Desai と Franklin（BMJ 2019;367:l5657） | 実務家向けの入門 | 重み付けの方法の選び方（IPTW、マッチングの重み、重なりの重みなど）と、確かめて報告する項目 |
| Yao ら（J Natl Cancer Inst 2017;109:djw323） | 系統的レビューと報告の指針 | がん研究とがんの外科研究の報告の質を調べ、医学研究全般に使える報告の指針を提案 |
| Zakrison ら（2018）[@Zakrison2018-ya] | 系統的レビューと報告の勧め | 救急外科の研究の報告の質を調べ、計画から報告までの勧めを提案 |
| Chen ら（Arthroscopy 2022）[@Chen2022-hf] | 臨床家向けの総説 | 傾向スコアマッチングの考え方、報告すべき項目、実例 |
| Lederer ら（Ann Am Thorac Soc 2019;16:22–28） | 雑誌の編集者による指針 | 呼吸器、睡眠、集中治療の雑誌の編集者が共同でまとめた、観察研究で因果を推定する研究の設計と報告の指針。交絡因子を事前の知識（DAG）で選ぶことなど |

Desai と Franklin、Yao ら、Lederer らの 3 本は、本書の文献リストにはまだ入っていないので、雑誌名と巻、ページで示しています。

### 雑誌の解説シリーズ {#series}

JAMA（Journal of the American Medical Association）の連載「JAMA Guide to Statistics and Methods」は、掲載論文を例に、統計の方法を 2 ページほどで解説します。傾向スコアに関係する回は次のとおりです。

| 回 | 内容 | 本書の関連する章 |
|----|------|------------------|
| 傾向スコア [@Haukoos2015-me] | 四つの使い方（マッチング、層別化、共変量調整、重み付け）、限界、読むときの注意 | [第 5 章](05_propensity-score-matching.md) |
| 対象集団を作る [@Thomas2020-ms] | マッチングと IPTW で、結果があてはまる集団が変わること | [6.5](06_iptw.md#estimands) |
| 重なりの重み [@Thomas2020-fr] | どちらの治療もありうる患者を重く見る重み。極端な重みが出ない | [6.5](06_iptw.md#estimands) |
| カーディナリティマッチング [@Niknam2022-xg] | バランスの条件を先に決め、それを満たす最大の組を作るマッチング | [5.5](05_propensity-score-matching.md#matching) |
| 適応による交絡 [@Kyriacou2016-ur] | 治療の選ばれ方そのものが交絡を生むこと | [第 3 章](03_causal-basics.md) |
| 因果 DAG [@Lipsky2022-xk] | 調整する変数を図で選ぶ | [3.2](03_causal-basics.md#dag) |
| 標的試験の模倣 [@Hernan2022-rl] | 観察データで「もし試験をしたら」を模倣する枠組み | [付録 B.4](B_reporting-guidelines.md#target) |

BMJ（British Medical Journal）にも方法論の解説記事があり、上の Desai と Franklin はその一つです。Nature Methods の連載「Points of Significance」は、生命科学の研究者向けに統計の基本を解説しています。傾向スコアを扱った回はありませんが、関連と因果の違いと交絡の考え方は「Association, correlation and causation」[@Altman2015-tw] にあります。

## E.2 設計：データを見る前に決めること {#design}

- **推定したいものを先に決めます。**全員での効果（ATE、average treatment effect、平均処置効果）か、治療を受けた患者での効果（ATT、average treatment effect on the treated、処置群での平均処置効果）かで、使う方法が変わります [@Austin2021-im]。マッチングは「相手が見つかった患者」、IPTW は「全員」、重なりの重みは「どちらの治療もありうる患者」についての答えになります [@Thomas2020-ms]。詳しくは [6.5](06_iptw.md#estimands) です。
- **試験の計画書のように書きます。**対象、治療の定義、追跡の開始、アウトカムを、標的試験の形で決めます [@Hernan2022-rl]。
- **どちらかの治療に絶対的な禁忌がある患者は、設計の段階で除きます** [@Austin2021-im]。ランダム化比較試験（randomized controlled trial、RCT）で組み入れないのと同じです。正値性の問題で、[7.1](07_assumptions-sensitivity.md#positivity) で扱います。
- **交絡因子を十分に測ります。**治療とアウトカムに共通の原因（交絡因子）があると、因果がなくても関連が生まれます [@Altman2015-tw]。傾向スコアがそろえるのは、測った変数だけです [@Austin2021-im]。治療の選ばれ方が予後と結びつく「適応による交絡」を、臨床の知識で洗い出します [@Kyriacou2016-ur]。
- **解析の計画を先に立て、早めに統計家に相談します** [@Zakrison2018-ya]。
- **アウトカムを見ないで、傾向スコアとバランスを作ります。**バランスが十分になってから、はじめてアウトカムを比べます [@Austin2021-im; @Stuart2010-ke]。

## E.3 傾向スコアのモデル {#ps-model}

- 入れる変数は、交絡因子、またはアウトカムの予後因子です [@Austin2021-im]。治療の選択にだけ関係し、アウトカムに関係しない変数は入れません [@Zakrison2018-ya]。選び方は DAG（directed acyclic graph、有向非巡回グラフ）で考えます [@Lipsky2022-xk]。
- 治療のあとに決まる変数は入れません。がんの外科研究の系統的レビューでは、9.3% の研究がこの誤りをしていました（Yao ら 2017）。
- $P$ 値による変数選択や、ふつうの回帰の診断は使いません [@Haukoos2015-me]。C 統計量でモデルの良し悪しを決めることもしません。目的は治療を当てることではなく、バランスをとることです（[5.3](05_propensity-score-matching.md#estimate)）。
- バランスが悪ければ、連続変数にスプラインを使う、交互作用を足すなどして、モデルを作り直します [@Austin2021-im]。
- 推定には普通ロジスティック回帰を使います。ランダムフォレストなどの機械学習の方法も使えます [@Austin2021-im]。

## E.4 方法を選ぶ {#choose-method}

- **まずマッチングか重み付けを考えます。**傾向スコアでの層別化や、傾向スコアを共変量に入れる方法は、オッズ比やハザード比で偏りが残りやすいことがわかっています [@Austin2012-dx; @Austin2021-im]。
- **マッチング**では、ロジットの尺度で標準偏差の 0.2 倍のキャリパーをつけた最近傍マッチングがよく使われます [@Austin2011-dk]（[5.5](05_propensity-score-matching.md#matching)）。対照の患者が治療群よりずっと多いときに向いています。治療群のうち相手が見つからなかった患者が多いと、推定する対象が変わり、偏りの原因になります [@Austin2021-im]。
- あとで男女別などのサブグループ解析をするなら、その変数では完全に一致させてマッチングします [@Austin2021-im]。
- ほかに、最適マッチング、1 対多のマッチング、フルマッチング、カーディナリティマッチング [@Niknam2022-xg] があります。
- **重み付け**では、ATE なら IPTW（安定化した重み）、ATT なら ATT の重みを使います [@Austin2021-im]。どちらの治療もありうる患者での効果を知りたいなら、重なりの重みが使えます [@Li2018-cj; @Thomas2020-fr]。群の違いが小さいときは、重なりの重みと IPTW の結果はほぼ同じです。違いが大きいほど、重なりの重みの利点が大きくなります [@Thomas2020-fr]。
- **結果を見てから方法を選んではいけません。**問いに合う方法を先に決めます（[6.5 の注意](06_iptw.md#estimands)）。

## E.5 重みを確かめる {#weights}

- 重みの分布（最小、最大、平均）を見て、報告します [@Austin2015-bw; @Austin2021-im]。安定化した重みなら、平均は 1 に近いはずです。1 から大きく離れていれば、傾向スコアのモデルか正値性に問題があります [@Cole2008-pa]。
- ごく少数の患者に大きな重みがかかると、推定が不安定になります。何を「大きい」とするかの決まりはありません [@Austin2021-im]。
- 対処には、重みを 99 パーセンタイルなどで頭打ちにする方法や、傾向スコアが 0.1 未満か 0.9 を超える患者を除く方法があります [@Austin2021-im]。どちらも推定する対象が少し変わります（[6.5](06_iptw.md#trimming)）。
- 有効サンプルサイズ（effective sample size、ESS）も、重みのばらつきの目安になります（[6.3](06_iptw.md#weights)）。

## E.6 バランスを確かめる {#balance}

- **標準化差（standardized mean difference、SMD）で確かめます。**0.1 未満がよく使われる目安です。ただし、広く認められた閾値ではありません [@Haukoos2015-me; @Austin2009-oz]。
- **$P$ 値でバランスを判断しません。**$P$ 値は例数で変わるうえ、今の標本がそろっているかではなく、仮想の母集団についての推論だからです [@Austin2009-oz; @Austin2021-im]。
- 連続変数では、分散の比や、分布の図（箱ひげ図、密度の図、QQ プロット）も見ます [@Austin2009-oz]。
- 推定した傾向スコアの分布を群で比べても、モデルが正しいかどうかはほとんどわかりません [@Austin2009-oz]。重なりの確認（[5.4](05_propensity-score-matching.md#overlap)）には使いますが、バランスの確認には個々の変数を見ます。
- マッチ後、または重み付け後の Table 1 を載せます [@Austin2021-im]。
- バランスが測れるのは、測った変数だけです。測っていない変数の差は残りえます [@Haukoos2015-me]。

## E.7 効果の推定と信頼区間 {#inference}

- マッチングや重み付けのあとは、RCT と同じ形で比べられます。リスク差、リスク比、NNT（number needed to treat、治療必要数）、Kaplan–Meier 曲線、Cox モデルです。オッズ比を出す必要はありません [@Austin2021-im]。
- **マッチングでは、組を考えた方法を使います。**2 値のアウトカムなら McNemar 検定など対応のある方法、Cox モデルなら頑健分散を使います [@Austin2011-xj; @Austin2021-im]（[5.7](05_propensity-score-matching.md#matched-inference)）。
- **重み付けでは、重みを考えた分散を使います。**頑健分散（サンドイッチ分散）か、ブートストラップです。ブートストラップでは、傾向スコアの推定を毎回やり直します [@Austin2015-bw; @Austin2021-im]（[6.5](06_iptw.md#effect)）。
- **未測定交絡の感度分析をします。**マッチングなら Rosenbaum の感度分析 [@Austin2021-im]、一般には E-value [@VanderWeele2017-qz] があります（[7.3](07_assumptions-sensitivity.md#e-value)）。

## E.8 報告のチェックリスト {#checklist}

上の指針 [@Austin2021-im; @Zakrison2018-ya; @Chen2022-hf]、Yao ら、Desai と Franklin が共通して求める項目をまとめました。論文を書くときも、読むときも使えます。

| 項目 | 書くこと | 本書 |
|------|----------|------|
| 推定したいもの | ATE、ATT、ATO（average treatment effect in the overlap population、重なり集団での平均処置効果）のどれか。その理由 | [6.5](06_iptw.md#estimands) |
| 傾向スコアのモデル | 入れた変数のすべてと、選んだ根拠（DAG など）。推定の方法（ロジスティック回帰など） | [5.3](05_propensity-score-matching.md#estimate) |
| 重なり | 群ごとの傾向スコアの分布の図 | [5.4](05_propensity-score-matching.md#overlap) |
| マッチングの方法 | 最近傍か最適か、復元の有無、比率、キャリパーの幅と尺度、完全一致させた変数。ほかの人が再現できる程度に | [5.5](05_propensity-score-matching.md#matching) |
| マッチングの結果 | 治療群のうち相手が見つかった人数と割合。外れた患者の特徴 | [5.5](05_propensity-score-matching.md#matching) |
| 重みの種類 | IPTW、安定化、ATT の重み、重なりの重みなど。頭打ちや除外の基準 | [6.5](06_iptw.md#trimming) |
| 重みの分布 | 最小、最大、平均。有効サンプルサイズ | [6.3](06_iptw.md#weights) |
| バランス | 調整前後の標準化差（表かラブプロット）。調整後の Table 1 | [5.6](05_propensity-score-matching.md#balance)、[6.4](06_iptw.md#balance) |
| 効果と区間 | 効果の指標と、その分散の求め方（組を考えた方法、頑健分散、ブートストラップ） | [5.7](05_propensity-score-matching.md#effect)、[6.5](06_iptw.md#effect) |
| 感度分析 | 未測定交絡の感度分析。方法を変えた解析 | [第 7 章](07_assumptions-sensitivity.md) |
| ソフトウェア | 使ったソフトウェアとバージョン | — |

研究全体の報告は STROBE、診療データなら RECORD、標的試験の形なら TARGET に沿います（[付録 B](B_reporting-guidelines.md#strobe)）。

## E.9 既報に多い誤り {#pitfalls}

系統的レビューは、同じ誤りを繰り返し見つけています。

| レビュー | 対象 | 主な結果 |
|----------|------|----------|
| Austin（2007）[@Austin2007-zr] | 心臓血管外科の 4 誌、60 本 | 31 本は組の作り方を十分に書いていませんでした。マッチ後の背景を適切な方法で比べた研究はありませんでした。組を考えた解析をしたのは 8 本（13%）だけで、39 本（65%）は独立な標本の方法を使っていました |
| Yao ら（2017） | がん研究 33 本、がんの外科研究 306 本 | 傾向スコアに入れた変数を書かない（12.1%、8.8%）、治療後の変数を入れる（3.4%、9.3%）、背景を比べない（21.9%、15.6%）、マッチングの方法を書かない（19.0%、36.1%） |
| Zakrison ら（2018）[@Zakrison2018-ya] | 救急外科の 71 本 | マッチングを使った 46 本のうち、バランスを報告したのは 19 本（41%）、適切な方法で確かめたのは 6 本（13%）。組を考えた解析は 35 本（76%） |
| Granger ら（BMC Med Res Methodol 2020;20:132） | 主な医学雑誌の 894 本 | 187 本（20.9%）は、傾向スコアを確かめたかどうかを書いていませんでした |

組を考えない解析としては、マッチ後の標本に対するカイ 2 乗検定、対応のない $t$ 検定、Wilcoxon の順位和検定、ログランク検定、ふつうの Cox モデルやロジスティック回帰がよく見られます [@Zakrison2018-ya]。

## E.10 日本語で読めるもの {#japanese}

日本語では、星野 [@Hoshino2009-book] が傾向スコアを理論から詳しく説明しています。ローゼンバウム [@Rosenbaum2024-book-ja] は傾向スコアの提案者の一人による入門書です。田中 [@Tanaka2022-book-rubin] の第 5、6 章は傾向スコアの性質と医学研究での交絡因子の選び方を、第 8 章は逆確率重み付けと重なりが崩れたときの対処を扱っています。

## 文献 {#references}

::: {#refs}
:::

本書の文献リストにまだ入っていない文献です。

- Desai RJ, Franklin JM. Alternative approaches for confounding adjustment in observational studies using weighting based on the propensity score: a primer for practitioners. BMJ. 2019;367:l5657. doi:10.1136/bmj.l5657
- Yao XI, Wang X, Speicher PJ, et al. Reporting and guidelines in propensity score analysis: a systematic review of cancer and cancer surgical studies. J Natl Cancer Inst. 2017;109(8):djw323. doi:10.1093/jnci/djw323
- Lederer DJ, Bell SC, Branson RD, et al. Control of confounding and reporting of results in causal inference studies. Guidance for authors from editors of respiratory, sleep, and critical care journals. Ann Am Thorac Soc. 2019;16(1):22–28. doi:10.1513/AnnalsATS.201808-564PS
- Granger E, Watkins T, Sergeant JC, Lunt M. A review of the use of propensity score diagnostics in papers published in high-ranking medical journals. BMC Med Res Methodol. 2020;20:132. doi:10.1186/s12874-020-00994-0

## まとめ

- 傾向スコアには公式の報告ガイドラインはまだありませんが、指針の勧めはほぼ共通です。
- 推定したいもの（ATE か ATT か）と解析の計画は、データを見る前に決めます。
- 傾向スコアのモデルは、バランスで判断します。$P$ 値や C 統計量では判断しません。
- バランスは標準化差で確かめ、$P$ 値では確かめません。
- マッチングでは組を、重み付けでは重みを考えた分散を使います。
- 変数、方法、重み、バランス、区間の求め方を、再現できる程度に書きます。

**最後のページです。**[目次に戻る](index.md)
