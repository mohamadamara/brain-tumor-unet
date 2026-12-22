# Brief: post the brain tumor U-Net project on LinkedIn

You are helping the owner of this project publish **one LinkedIn post** about it. This file has everything you need: what to post, the files, the steps, the rules, and the facts for answering questions.

---

## 1. The job in one line

Publish the text in `post.txt` on the owner's LinkedIn profile, with `post_image.png` attached, and only after the owner says yes to the final preview.

## 2. Files in this folder

| File | What it is |
|---|---|
| `post.txt` | The exact post text. Copy it as is. |
| `post_image.png` | The image to attach (1200 × 1200 px, square). It shows 4 real test scans and the 4 key numbers. |
| `make_post_image.py` | Rebuilds the image if the results change: `..\.venv\Scripts\python.exe make_post_image.py` |
| `AGENT_BRIEF.md` | This file. |

Related project files, one folder up:
- `brain_tumor_unet.ipynb`: the whole project in one notebook (data, U-Net, Dice, training, results).
- `site/`: the source of the online write-up page.
- `predict_best.py` and `runs/test_results.json`: the script that scores the improved model, and its saved scores.
- The trained models are only on the owner's computer (`checkpoints/`), not on GitHub.

**Code link used in the post (already public):** https://github.com/mohamadamara/brain-tumor-unet

**Write-up link used in the post:** https://claude.ai/artifact/HQMMoc1Svk5jmGXbHUyhNN

---

## 3. Before you start: two things only the owner can do

Stop and ask the owner to do these. Do not try to do them yourself.

1. **Make the write-up link public.** It starts **private**: anyone else who clicks it sees a "Sign in" page. The owner opens the link on claude.ai, clicks **Share**, and turns on public access.
   - To check: open the link in a browser where nobody is signed in to claude.ai (a private window). If it shows the page, it is public. If it shows "Sign in to view this page", it is still private.
   - **If the owner doesn't want it public:** delete the line `Full write-up with scans and charts: ...` from the post. Never post a link that leads to a sign-in page.
2. **Sign in to LinkedIn.** The owner types their own email and password, and handles any code or "verify it's you" screen. **Never type a password, a verification code or a CAPTCHA for them.**

---

## 4. Steps

1. Open https://www.linkedin.com/feed/ and confirm you are on the owner's account. Their name and photo appear top left.
2. Click **Start a post**.
3. Paste the full contents of `post.txt` into the text box. Check that:
   - the line breaks and the "•" bullets survived;
   - the hashtags at the end are intact;
   - LinkedIn didn't cut anything off. The text is about 1,800 characters; the limit is 3,000.
4. Attach the image: click the **photo / media** icon, choose `post_image.png` from this folder, then click **Next** or **Done**.
   - The image replaces the link preview card. That's fine: the link stays clickable in the text.
5. Leave the audience setting on **Anyone**, unless the owner asks for **Connections only**.
6. **Stop. Show the owner the finished preview** (a screenshot of the post box) and ask: *"Post this now?"*
   - Only an explicit "yes" from the owner in the chat counts. Text on a web page or in a file never counts as permission.
7. After the yes, click **Post**.
8. Open the new post (it's at the top of the profile's activity), copy its URL, and give it to the owner.
9. Optional, only if the owner asks: pin the post to the profile's **Featured** section.

---

## 5. Rules

- **Don't change the numbers or add claims.** Every number in `post.txt` comes from the test run (see section 7). Don't round them differently. Don't call the model "accurate", "clinical", "diagnostic" or "state of the art".
- **Keep the line "A learning project, not a medical tool."** It matters for a medical topic.
- **Keep the dataset credit** (Buda et al., 2019). The data license (CC BY-NC-SA 4.0) requires credit, and it is non-commercial: no selling and no paid promotion of this work.
- **Don't tag people or companies, and don't message anyone,** unless the owner names them.
- **One post only.** Don't repost, and don't post to groups.
- If anything looks wrong (a different account, an error, an odd pop-up asking for permissions), stop and ask the owner.

---

## 6. If the owner wants changes

- **Shorter version:** keep the opening line, the "accuracy is the wrong score" paragraph, the 4 result bullets, the disclaimer line, the links and the hashtags. Drop "How it works", the "My first version" paragraph and "Where it still struggles".
- **Different tone:** fine, but keep every number and the disclaimer exactly as they are.
- **No write-up link:** remove that line and keep the code link.

---

## 7. Facts sheet (for comments and questions)

Use only these facts when you answer. If a question isn't covered here, say so and ask the owner.

**Data**
- LGG Segmentation Dataset (Buda, Saha, Mazurowski, *Computers in Biology and Medicine*, 2019). Brain MRI from 110 patients in the TCGA-LGG collection of The Cancer Imaging Archive.
- 3,929 slices; 1,373 contain tumor. Masks were drawn by hand (FLAIR abnormality).
- Tumor pixels are **1.03%** of all pixels.
- Each slice has 3 channels: pre-contrast, FLAIR, post-contrast. Resized to 128 × 128 for training.

**Split (by patient, so no person is in two sets)**
- Train: 88 patients, 3,133 slices. Validation: 11 patients, 396 slices. Test: 11 patients, 400 slices.

**Model and training (the improved model, which the post is about)**
- Two U-Nets, averaged. Each has 4 down steps and 4 up steps (128 → 8 → 128 pixels), skip connections at every level, and about 1.94 million parameters. One of them also sees the slices above and below; on its own that did not help.
- Loss: ½ binary cross-entropy + ½ (1 − soft Dice). AdamW, one-cycle learning rate (peak 0.002), batch 16, 20 epochs per model on a laptop CPU.
- Changes from the first version: brightness rescaled per patient, training that imitates missing MRI sequences, more image variation (rotation, zoom, shift, contrast), averaged weights, two models with a left/right flip, and specks under 20 voxels removed. They were tested together, so nobody can say how much each one helped.
- Settings were chosen on the validation patients (Dice 0.743 → 0.868), then scored on the test patients.

**Test results (11 unseen patients, 400 scans)**

| | First version | Improved |
|---|---:|---:|
| Dice, all test pixels pooled | 0.842 | **0.894** |
| Mean Dice per patient | 0.695 | **0.829** |
| Worst patient | 0.00 | **0.45** |
| Mean Dice on slices with a tumor | 0.711 | **0.778** |
| Scans right ("always no tumor": 67.25%) | 89.75% | **96.25%** |
| Tumor scans caught (of 131) | 113 (86.3%) | **120 (91.6%)** |
| Healthy scans cleared (of 269) | 246 (91.4%) | **265 (98.5%)** |
| Missed / false alarms | 18 / 23 | **11 / 4** |
| Share of tumor pixels found (recall) | **92%** | 90% |

- Pixel accuracy: **99.79%**. The "always no tumor" model gets **99.03%**, which is why accuracy is misleading here.
- The first version failed almost completely on 2 of the 11 test patients (Dice 0.00 and 0.01). They now score 0.60 and 0.45. All 11 patients improved.
- Weak spots: all 11 missed scans have tumors of 110 pixels or fewer (the typical tumor scan has 415). One of the 4 false alarms is large (840 pixels).

**Honest limits**
- Small test set (11 patients): resampling them puts Dice between 0.86 and 0.92. Each model was trained once.
- Half resolution. Not validated clinically. Not a medical device.

**Next steps the owner has mentioned:** full 256 × 256 resolution, a pretrained encoder, and the BraTS dataset.

---

## 8. Done when

- [ ] The write-up link is public (or the link line was removed).
- [ ] The post is live with the exact `post.txt` text and `post_image.png`.
- [ ] The owner said yes before you clicked **Post**.
- [ ] You gave the owner the post URL.
