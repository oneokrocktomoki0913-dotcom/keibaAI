# 🏇 JRA・地方GⅠ競馬予測 ＆ 自動学習システム（スマホ・クラウド完全対応版）

中央競馬（JRA）重賞・GⅠおよび地方ダートグレード競走（東京大賞典・帝王賞・JBC・川崎記念など）に対応した、**2段階LightGBM × Shin市場オッズ統合 × 自律再学習**システムです。

---

## 📱 PC電源OFFで「スマホだけで閲覧 ＆ 自動学習」する手順（約5分・無料）

### ステップ1: GitHubに新しいリポジトリを作ってアップロードする
1. [GitHub](https://github.com/) にログインし、右上の **「+」 ➔ 「New repository」** を開きます。
2. リポジトリ名（例: `keiba-ai`）を入力します（自分専用にしたい場合は **Private** を選んでも無料プランの枠内で動作します。GitHub Actionsの無料実行時間を無制限にしたい場合は **Public** にします）。
3. **「Create repository」** を押します。
4. 作成直後の画面にある **「uploading an existing file」** リンクをクリックし、PCの **`C:\Tools\競馬予測_GitHubアップロード用`** フォルダの中身をすべてドラッグ＆ドロップして **「Commit changes」** を押します。
   - ※ `C:\Tools\競馬予測_GitHubアップロード用` には、重い `.venv` や一時キャッシュを除いた **クラウド公開に必要なファイル一式（約8MB）だけ** を自動でまとめてあります！
   - ※ GitHub Desktop をお使いの場合は、`C:\Tools\競馬予測` フォルダをそのまま追加して Push しても `.gitignore` が自動で不要ファイルを除外します。

### ステップ2: GitHub Actions（自動予測・結果確認・自動学習）を有効にする
1. GitHubリポジトリ上部の **「Actions」** タブを開きます。
2. 初回のみ緑色のボタン（`I understand my workflows, go ahead and enable them` 等）が出た場合はクリックして有効化します。
3. 左側の **`Keiba Auto-Pilot (Predict -> Settle -> Learn)`** を開き、右側の **「Run workflow」** を1回押して緑色のチェック（✅）がつけば自動運転の準備完了です！
   - 以後は **自宅PCの電源が切れていても**、毎日 09:15 と 13:00〜21:40（日本時間・20分おき）にクラウド上で自動巡回し、**発走直前予測 ➔ 確定結果精算 ➔ モデル自動再学習 ➔ GitHubへのデータ自動保存** を繰り返します。

### ステップ3: Streamlit Community Cloud でスマホ用URLを発行する
1. [Streamlit Community Cloud (share.streamlit.io)](https://share.streamlit.io/) にアクセスし、**「Continue with GitHub」** でログインします。
2. 右上の **「Create app」** ➔ **「Yup, I have an app」** を選びます。
3. 以下を選択して **「Deploy!」** を押します：
   - **Repository**: 先ほど作成したリポジトリ（例: `あなたのID/keiba-ai`）
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. 1〜2分ほどでアプリが立ち上がり、専用URL（`https://〇〇.streamlit.app`）が発行されます。
5. そのURLをスマホの Safari / Chrome で開いて **「ホーム画面に追加」** しておけば、スマホアプリ感覚でいつでもどこでも最新予測・出馬表確認・学習済み過去レース閲覧が使えます！
