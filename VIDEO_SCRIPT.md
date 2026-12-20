# Demo video: about 90 seconds

No webcam or editing needed: one screen recording with your voice. If you'd rather not talk, record without sound and put the lines below on screen as captions in the YouTube editor.

## Before you hit record (5 min)

1. **Make fresh runs so they're easy to find in Sentry.** In PowerShell, in the project folder:
   ```powershell
   .\.venv\Scripts\python.exe run_demo.py --mode both --run-tag video
   ```
   Wait one minute, then check Sentry: **Explore → Agents → Conversations** should list `conv_waterfall_buggy_video` and `conv_waterfall_fixed_video`.
2. **Open these tabs in your browser, in this order:**
   - Tab 1: the GitHub repo, https://github.com/Square-4/sentry-waterfall-agent
   - Tab 2: Sentry **Explore → Agents**, time range **1H**
3. **Have PowerShell open in the project folder,** the window big and the font zoomed in (Ctrl + mouse wheel).
4. **Close everything private:** email, chats, other tabs. Turn off notifications (Windows: Focus / Do not disturb).
5. **Do a practice read of the script once.** It's fine to sound normal; don't try to sound like an ad.

**To record:** Windows 11 Snipping Tool (**Win + Shift + R**, drag over the whole screen, press Start). To stop, use the stop button at the top. The video is saved to `Videos\Screen Recordings`.

---

## The script

### 1. The problem (0:00–0:15) | show: GitHub repo page

> "I run a waterfall LLM router: if one model fails, it falls to the next. The problem is it always *looks* healthy. If any model answers, you get 200 OK, even when things are breaking underneath and the bill is going up. So I traced an agent on top of it with Sentry Agent Tracing."

### 2. Run it (0:15–0:30) | show: PowerShell

Run `.\.venv\Scripts\python.exe run_demo.py --mode both --run-tag video` and let the table print.

> "Same 4-turn conversation, twice: once with the bugs, once fixed. The fixed version is about 3 times faster, uses 80% fewer tokens, and is about 90 times cheaper. Let's see why in Sentry."

### 3. The buggy run (0:30–1:00) | show: Sentry

Go to **Explore → Agents → Conversations**, then click the **buggy** one.

> "Here's the buggy conversation: 20 LLM calls, 13 errors, 7 cents."

Click the first trace link (the turn with the most spans). Open the **Agent Activity** tab. Click the first red `primary-pro-sim` row.

> "Turn one. The first model is rate-limited, a 429. The second one returns 200 but the stream is empty. Then the router does it *again*, and again. It never remembers a model is down."

Point at the red `search_docs` rows.

> "And here the agent calls a tool with bad arguments three times in a row, because the error message didn't say what was wrong."

Scroll to the bottom and point at `fallback-heavy-128k-sim`.

> "Worst one: the tools dumped full logs into the prompt, so it got too big for the cheap model, and everything spilled onto the model that's 20 times more expensive. No error at all. Just 200 OK."

### 4. The fixed run (1:00–1:20) | show: Sentry

Go back to **Conversations**, click the **fixed** one, open its first trace → **Agent Activity**.

> "Fixed version. Each broken model fails once, then gets skipped. That's a circuit breaker. The tool error now says exactly which field is wrong, so the agent fixes it on the next try. And smaller tool outputs keep every call on the cheap model."

### 5. Wrap (1:20–1:30) | show: Conversations list (buggy and fixed side by side)

> "Seven cents down to under a tenth of a cent, and I'd never have seen it without tracing every attempt, not just the one that worked. The code's on GitHub, link in the post."

Stop recording.

---

## After recording

1. **Watch it once.** If you said something wrong, just record again; 90 seconds is quick.
2. **Upload to YouTube as "Unlisted"** (anyone with the link can watch; it won't show in search). Title, for example: *Sentry Agent Tracing: waterfall LLM router demo*.
3. **In the DEV post, replace the `[INSERT VIDEO LINK ...]` line with:**
   ```
   {% embed https://www.youtube.com/watch?v=YOUR_VIDEO_ID %}
   ```
