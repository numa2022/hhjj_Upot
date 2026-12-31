# hhjj_Upot

> **開発中 (Work in Progress)**  
> このリポジトリは研究用の作業途中コードです。仕様・入出力・数値の扱いは予告なく変わります。再現計算や公開利用を前提とした安定版ではありません。

立方晶 $f$ 電子系向けに、結晶場 (CEF) とクーロン相互作用を $j$-$j$ 結合基底で組み立てるスクリプトです。標準的な $j=5/2$ だけの模型に、スピン軌道結合の $1/\lambda$ 一次摂動として $j=7/2$ の効果を入れます。理論メモは `doc/jj_model.tex` にあります。

## できること

`gen_jjint.py` が次を計算します。

1. CEF パラメータ $w, x$ から $B_{40}, B_{60}$ を決め、$(l,m,\sigma)$ 基底の CEF 行列を作る
2. Clebsch–Gordan 係数で $(j,\mu)$ 基底へ変換する（$j=5/2$ と $j=7/2$）
3. $j=5/2$ 部分の零次 CEF（`Hcef_0`）と、$j=7/2$ を経由する一次補正（`Hcef_1`）を足す
4. `mode_material = True` のとき、Wannier90 形式の `*_hr.dat` から局所ハミルトニアンを読み、$4f$ 準位シフト $E_s$ を推定する
5. DCore の相互作用テンソル `umat.in.npy` から、同じ摂動補正を入れた $j=5/2$ の $U$ 行列を作る

## 必要なもの

- Python 3
- NumPy
- SymPy
- tqdm（進捗表示。クラスターに無い場合は `from tqdm import tqdm` を外し、ループを素の `for` にすれば動きます）

クラスター環境では、追加パッケージを入れられないことがあります。その場合は上記のフォールバックで実行してください。

## 入力ファイル

| ファイル | 役割 |
|---|---|
| `gen_jjint.py` 先頭のパラメータ | $w, x, \zeta$、Slater–Condon 係数、基底順、`mode_material`、`e_f` など |
| `umat.in.npy` | DCore が出力した 14×14×14×14 の相互作用。基底順はコード内 `intall_basis` と一致させる |
| `*_rem_hr.dat` | Wannier90 の `hr.dat` 形式。**ファイルサイズが大きいので Git には含めません。** ローカルに置いて `filename` と `hr_order` を合わせる |

`hr.dat` の各行は `Rx Ry Rz orb1 orb2 Re Im` です。スクリプトは $R=(0,0,0)$ かつ軌道番号が `hr_order` に含まれる要素だけを 6×6 行列 `Hr` に集めます。

$$
E_s = \frac{\mathrm{Tr}(H_r)}{6}
$$

は `hr.dat` から毎回計算され、固定値ではありません。`mode_material = True` のとき、出力の一体ポテンシャル対角には $H_{\mathrm{CEF}} + E_s + e_f$ が乗ります。

## 使い方

1. `gen_jjint.py` の「User Input / Settings」を対象物質に合わせる
2. `mode_material = True` なら、指定した `*_rem_hr.dat` を作業ディレクトリに置く
3. 実行する

```bash
python3 gen_jjint.py
```

`mode_material = False` は局所模型で、`hr.dat` は読みません(hr.dat内の4fエネルギーシフトの差し引きが考慮される)。

## 出力（`out/`）

| ファイル | 内容 |
|---|---|
| `jpot.in` | 零次の CEF（`Hcef_0`） |
| `pot.in` | `Hcef_0 + Hcef_1`。材料モードではさらに $E_s + e_f$ |
| `umat_out.npy` | $j=5/2$（6軌道）の補正済み相互作用 |
| `out.log` | 行列の実部など |
| `replace_hr.dat` | 材料モード時、局所 4f ブロックを 0 にした `hr.dat`（こちらも大きいので Git 対象外） |

## ディレクトリ

```
.
├── gen_jjint.py          # 本体
├── umat.in.npy           # 入力の相互作用
├── prcdni4_Umat/         # U を変えた umat の例
├── doc/                  # 理論ノート（開発中）。論文 PDF は含めない
├── out/                  # 実行結果
└── *_rem_hr.dat          # ローカル専用（リポジトリに含めない）
```

## GitHub に上げないもの

次は `.gitignore` で除外しています。手元のファイルはそのまま残ります。

- `*_hr.dat` と生成物の `replace_hr.dat`（1 ファイルあたり約 90MB）。計算するマシンへは別途コピーしてください
- `doc/ref/` 内の論文 PDF
- `test_umat_0/`
- `*.bak`（例: `umat.in.npy.bak`）

## 注意

- 基底の並び（`ls_basis`, `f1_basis`, `jj_basis`, `intall_basis`, `hr_order`）は、Wannier / DCore 側と一致している必要があります
- コード内の TODO にあるように、未実装の変換や検証が残っています
- 数値・式・ファイル名は開発中のため、この README よりコード本体が優先です
