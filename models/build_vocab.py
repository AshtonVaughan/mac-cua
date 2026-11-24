#!/usr/bin/env python3
"""Generate expanded ~100-class UI icon vocabulary + 14 explicit negative rejection classes
for SigLIP2-Base CoreML zero-shot + visual prototype classification.
"""
import json
from pathlib import Path
from tokenizers import Tokenizer

PROJ = Path("/Users/ashtonv/.gemini/antigravity/scratch/mac-cua")
BENCH = Path("/Users/ashtonv/.gemini/antigravity/scratch/mac-cua-bench")

# (label, sf_symbol_or_None, descriptive_phrase, is_negative)
POSITIVE_ICONS = [
    ("settings", "gearshape", "settings gear cog icon"),
    ("search", "magnifyingglass", "search magnifying glass icon"),
    ("close", "xmark", "close cancel x cross icon"),
    ("back", "chevron.left", "back left arrow chevron icon"),
    ("forward", "chevron.right", "forward right arrow chevron icon"),
    ("up", "chevron.up", "upward chevron arrow icon"),
    ("down", "chevron.down", "dropdown downward chevron arrow icon"),
    ("refresh", "arrow.clockwise", "refresh reload circular arrow icon"),
    ("home", "house", "home house icon"),
    ("menu", "line.3.horizontal", "hamburger menu three horizontal lines icon"),
    ("more", "ellipsis", "more options three dots ellipsis icon"),
    ("more_vertical", "ellipsis.circle", "vertical three dots more menu icon"),
    ("add", "plus", "add create plus sign icon"),
    ("remove", "minus", "remove subtract minus sign icon"),
    ("trash", "trash", "trash can delete bin icon"),
    ("edit", "pencil", "edit pencil write icon"),
    ("copy", "doc.on.doc", "copy duplicate documents icon"),
    ("paste", "doc.on.clipboard", "paste clipboard icon"),
    ("share", "square.and.arrow.up", "share export box arrow up icon"),
    ("download", "arrow.down.circle", "download arrow down icon"),
    ("upload", "arrow.up.circle", "upload submit arrow up icon"),
    ("star", "star", "favorite star icon"),
    ("heart", "heart", "like heart love icon"),
    ("bell", "bell", "notification bell alert icon"),
    ("user", "person.circle", "user profile person account icon"),
    ("users", "person.2", "team group multiple users icon"),
    ("lock", "lock", "lock security padlock icon"),
    ("unlock", "lock.open", "unlocked open padlock icon"),
    ("key", "key", "key password credential icon"),
    ("shield", "shield", "security shield protection icon"),
    ("eye", "eye", "eye view visibility show icon"),
    ("eye_off", "eye.slash", "hidden eye slash hide icon"),
    ("folder", "folder", "folder directory icon"),
    ("document", "doc.text", "document text file page icon"),
    ("calendar", "calendar", "calendar date schedule icon"),
    ("clock", "clock", "clock time history recent icon"),
    ("mail", "envelope", "mail email envelope icon"),
    ("inbox", "tray", "inbox tray icon"),
    ("archive", "archivebox", "archive box icon"),
    ("chat", "bubble.left", "chat message speech bubble icon"),
    ("send", "paperplane", "send paper airplane icon"),
    ("filter", "line.3.horizontal.decrease", "filter funnel lines icon"),
    ("sort", "arrow.up.arrow.down", "sort up down arrows icon"),
    ("play", "play.fill", "play triangle media button icon"),
    ("pause", "pause.fill", "pause two vertical bars media icon"),
    ("stop", "stop.fill", "stop square media button icon"),
    ("volume", "speaker.wave.2", "volume sound speaker icon"),
    ("mute", "speaker.slash", "mute silent speaker slash icon"),
    ("microphone", "mic", "microphone voice recording icon"),
    ("camera", "camera", "camera photo lens icon"),
    ("video", "video", "video camera call icon"),
    ("image", "photo", "image picture gallery mountain icon"),
    ("music", "music.note", "music audio note icon"),
    ("headphones", "headphones", "headphones audio icon"),
    ("terminal", "terminal", "terminal command prompt console icon"),
    ("code", "chevron.left.forwardslash.chevron.right", "code angle brackets programming icon"),
    ("bug", "ladybug", "bug debug insect icon"),
    ("git_branch", "arrow.triangle.branch", "git branch fork merge icon"),
    ("database", "cylinder.split.1x2", "database cylinder storage icon"),
    ("cloud", "cloud", "cloud storage sync icon"),
    ("server", "server.rack", "server rack infrastructure icon"),
    ("sparkle_ai", "sparkles", "ai sparkles magic stars icon"),
    ("puzzle", "puzzlepiece.extension", "extension plugin puzzle piece icon"),
    ("link", "link", "link chain hyperlink icon"),
    ("external_link", "arrow.up.right.square", "external link open in new tab icon"),
    ("sidebar", "sidebar.left", "sidebar panel layout toggle icon"),
    ("split_view", "rectangle.split.2x1", "split view layout panes icon"),
    ("expand", "arrow.up.left.and.arrow.down.right", "expand fullscreen maximize icon"),
    ("collapse", "arrow.down.right.and.arrow.up.left", "collapse exit fullscreen icon"),
    ("info", "info.circle", "information circle i icon"),
    ("warning", "exclamationmark.triangle", "warning alert triangle exclamation icon"),
    ("help", "questionmark.circle", "help question mark circle icon"),
    ("check", "checkmark", "checkmark done confirm tick icon"),
    ("dark_mode", "moon", "dark mode crescent moon icon"),
    ("light_mode", "sun.max", "light mode brightness sun icon"),
    ("pin", "pin", "pin pushpin icon"),
    ("print", "printer", "printer print icon"),
    ("save", "square.and.arrow.down", "save disk download icon"),
    ("attachment", "paperclip", "attachment paperclip icon"),
    ("wifi", "wifi", "wifi wireless signal icon"),
    ("bluetooth", "antenna.radiowaves.left.and.right", "wireless signal radio icon"),
    ("battery", "battery.100", "battery power level icon"),
    ("power", "power", "power shutdown button icon"),
    ("globe", "globe", "globe web internet browser icon"),
    ("compass", "safari", "compass browser navigation icon"),
    ("cart", "cart", "shopping cart ecommerce icon"),
    ("credit_card", "creditcard", "credit card payment billing icon"),
    ("sliders", "slider.horizontal.3", "sliders adjust preferences icon"),
    ("grid", "square.grid.2x2", "grid four squares apps view icon"),
    ("list", "list.bullet", "bulleted list view icon"),
    ("table", "tablecells", "spreadsheet table grid cells icon"),
    ("chart", "chart.bar", "bar chart analytics graph icon"),
    ("undo", "arrow.uturn.backward", "undo curved arrow left icon"),
    ("redo", "arrow.uturn.forward", "redo curved arrow right icon"),
    ("bookmark", "bookmark", "bookmark ribbon save icon"),
    ("tag", "tag", "tag price label icon"),
    ("flag", "flag", "flag report mark icon"),
    ("zoom_in", "plus.magnifyingglass", "zoom in magnifying glass plus icon"),
    ("zoom_out", "minus.magnifyingglass", "zoom out magnifying glass minus icon"),
    ("thumbs_up", "hand.thumbsup", "thumbs up approve icon"),
    ("thumbs_down", "hand.thumbsdown", "thumbs down reject icon"),
    ("emoji", "face.smiling", "smiley face emoji reaction icon"),
    ("keyboard", "keyboard", "keyboard shortcuts input icon"),
    ("layers", "square.3.layers.3d", "layers stack design icon"),
    ("logout", "rectangle.portrait.and.arrow.right", "logout sign out door arrow icon"),
    ("new_tab", "plus.square", "new tab window square plus icon"),
]

# Explicit negative / non-icon classes to suppress false positives on text, logos, photos, and UI chrome!
NEGATIVE_CLASSES = [
    ("__neg_text", None, "cropped plain text letters words or paragraph snippet"),
    ("__neg_code", None, "cropped source code syntax text lines from an editor"),
    ("__neg_blank", None, "empty solid color background blank rectangle or divider"),
    ("__neg_chrome", None, "plain window border shadow scrollbar or empty toolbar strip"),
    ("__neg_photo", None, "real photograph person face landscape or colorful thumbnail image"),
    ("__neg_logo", None, "colorful brand app logo mascot or stylized company trademark"),
    ("__neg_badge", None, "colored notification pill number counter or status dot"),
    ("__neg_progress", None, "horizontal progress bar loading track or empty input box"),
    ("__neg_chart_data", None, "dense data plot dense table numbers or timestamp string"),
    ("__neg_avatar", None, "circular profile portrait photo or user initials circle"),
    ("__neg_noise", None, "blurry unreadable partial UI fragment or clipped edge"),
    ("__neg_window_dots", None, "macos red yellow green traffic light window close minimize buttons"),
]

POS_TEMPLATES = [
    "a minimalist computer UI {desc}",
    "a software toolbar icon showing a {desc}",
    "a vector glyph icon of {desc}",
    "{desc}",
]
NEG_TEMPLATES = [
    "a screenshot crop of {desc}",
    "{desc}",
]

siglip_tok = Tokenizer.from_file(str(BENCH / "models" / "siglip2" / "tokenizer.json"))
cfg = json.loads((BENCH / "models" / "siglip2" / "config.json").read_text())
eos_id = siglip_tok.token_to_id("<eos>") or 1
pad_id = siglip_tok.token_to_id("<pad>") or 0


def encode_siglip(text: str) -> list[int]:
    ids = siglip_tok.encode(text.lower(), add_special_tokens=False).ids[:63]
    ids.append(eos_id)
    if len(ids) < 64:
        ids.extend([pad_id] * (64 - len(ids)))
    return ids


entries = []
for label, sf_symbol, desc in POSITIVE_ICONS:
    entries.append({
        "label": label,
        "sf_symbol": sf_symbol or "",
        "is_negative": False,
        "desc": desc,
        "siglip_ids": [encode_siglip(t.format(desc=desc)) for t in POS_TEMPLATES],
    })

for label, _, desc in NEGATIVE_CLASSES:
    entries.append({
        "label": label,
        "sf_symbol": "",
        "is_negative": True,
        "desc": desc,
        "siglip_ids": [encode_siglip(t.format(desc=desc)) for t in NEG_TEMPLATES],
    })

out_path = PROJ / "models" / "vocab_tokens.json"
out_path.write_text(json.dumps({
    "positive_count": len(POSITIVE_ICONS),
    "negative_count": len(NEGATIVE_CLASSES),
    "count": len(entries),
    "siglip_config": cfg,
    "entries": entries,
}))
print(f"Wrote {len(POSITIVE_ICONS)} positive icon classes + {len(NEGATIVE_CLASSES)} negative rejection classes -> {out_path}")
