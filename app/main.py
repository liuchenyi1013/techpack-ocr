# app/main.py
import os
import json
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
import re
import time
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont
from paddleocr import PaddleOCR

from app.geometry import (
    quad_to_xywh,
    rect_overlap_ratio,
    rect_union_xywh,
)
from app.textnorm import (
    normalize_text_general,
    is_measurement_or_unit_token,
)
from app.ocr_service import (
    run_ocr,
    run_local_ocr_on_roi,
)
from app.translation_service import (
    make_translator,
    TranslationCache,
    Glossary,
    translate_one,
    translate_group_merged_safe,
    should_translate_default,
    should_translate_in_table,
    is_suspicious_translation,
    is_bad_cached_translation,
    log_group_event,
)
from app.region_service import (
    detect_regions_by_detect_table_style,
    is_inside_any,
    group_items_into_paragraphs,
    cluster_items_into_blocks,
)

from app.table_service import (
    detect_table_cells_in_rect,
    ocr_each_table_cell,
    rect_is_inside_any_cell,
    box_crosses_grid_lines,
    local_ocr_split_table_box,
)
from app.render_service import (
    estimate_text_color_bgr_strict,
    pick_contrast_text_color_rgb,
    estimate_alignment_in_cell,
    estimate_is_bold,
    render_translation_on_image,
    overlay_table_grid_lines,
)


def main(
    image_path: str,
    out_image_path: str = "output/translated.png",
    out_json_path: str = "output/result.json",
    out_debug_path: Optional[str] = "output/debug_regions.png",
    font_path: str = "assets/fonts/SourceHanSansSC-Regular.otf",
    bold_font_path: Optional[str] = "assets/fonts/SourceHanSansSC-Bold.otf",
    translator_name: str = "dummy",
    deepl_api_key: Optional[str] = None,
    cache_path: str = "output/translation_cache.json",
    glossary_path: str = "assets/glossary_fashion_v2.json",
    ocr_lang: str = "en",
    table_split_mode: str = "local_append",
    debug: bool = False,   # ← 新增
):
    os.makedirs("output", exist_ok=True)
    group_log_path = "output/group_log.jsonl"
    try:
        if os.path.exists(group_log_path):
            os.remove(group_log_path)
    except Exception:
        pass

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(image_path)

    region = detect_regions_by_detect_table_style(image_bgr)
    table_rect = region["table_rect"]
    image_rects = region["image_rects"]
    drawing_rects = region["drawing_rects"]

    if debug:
        cv2.imwrite("output/debug_detect_gray.png", region["debug"]["gray"])
        cv2.imwrite("output/debug_detect_bw.png", region["debug"]["bw"])
        cv2.imwrite("output/debug_detect_h_lines.png", region["debug"]["h_lines"])
        cv2.imwrite("output/debug_detect_v_lines.png", region["debug"]["v_lines"])
        cv2.imwrite("output/debug_detect_grid.png", region["debug"]["grid"])
        cv2.imwrite("output/debug_detect_grid_closed.png", region["debug"]["grid_closed"])

    if out_debug_path:
        dbg = image_bgr.copy()
        if table_rect:
            x, y, w, h = table_rect
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (0, 255, 255), 4)
            cv2.putText(dbg, "TABLE", (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        for (x, y, w, h) in image_rects:
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (0, 0, 255), 4)
            cv2.putText(dbg, "PHOTO(IMAGE)-PROTECT", (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        for (x, y, w, h) in drawing_rects:
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (255, 0, 255), 4)
            cv2.putText(dbg, "DRAWING-TRANSLATE", (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
        if debug:
            cv2.imwrite(out_debug_path, dbg)

    items = run_ocr(image_path, lang=ocr_lang)
    rects = [quad_to_xywh(it.bbox) for it in items]

    translator = make_translator(translator_name, api_key=deepl_api_key, target_lang="ZH")
    cache = TranslationCache(cache_path)
    purged = cache.purge_tag_leaks()
    bad_purged = cache.purge_known_bad_entries()
    if purged:
        print(f"[CACHE] Purged {purged} tag-leak entries.")
    if bad_purged:
        print(f"[CACHE] Purged {bad_purged} bad cached entries.")

    glossary = Glossary(glossary_path) if glossary_path else Glossary(None)

    table_cells: List[Dict[str, Any]] = []
    table_cells_debug: Dict[str, Any] = {}
    if table_rect is not None:
        pack = detect_table_cells_in_rect(
            image_bgr, table_rect,
            adapt_block=31, adapt_c=15,
            kernel_scale=30,
            open_iter=1, close_iter=2,
            close_kernel=(5, 5),
            merge_dist=8,
            row_tol=8, col_tol=8,
            edge_on_ratio=0.65,
            min_cell_w=18, min_cell_h=14,
            crop_inset=1,
        )
        table_cells = pack.get("cells") or []
        table_cells_debug = pack.get("debug") or {}
        table_cell_ocr_results: List[Dict[str, Any]] = []
        if table_cells:
            table_cell_ocr_results = ocr_each_table_cell(
                image_bgr=image_bgr,
                table_cells=table_cells,
                lang=ocr_lang,
                pad=2,
                min_text_conf=0.0,
            )

        if debug and table_cells_debug:
            cv2.imwrite("output/debug_tablecell_bw.png", table_cells_debug["bw"])
            cv2.imwrite("output/debug_tablecell_h_lines.png", table_cells_debug["h_lines"])
            cv2.imwrite("output/debug_tablecell_v_lines.png", table_cells_debug["v_lines"])
            cv2.imwrite("output/debug_tablecell_grid_closed.png", table_cells_debug["grid_closed"])
            cv2.imwrite("output/debug_tablecell_intersections.png", table_cells_debug["intersections"])

        if debug and table_cells:
            dbg2 = image_bgr.copy()
            for c in table_cells:
                x, y, w, h = c["rect_xywh"]
                cv2.rectangle(dbg2, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imwrite("output/debug_table_cells_overlay.png", dbg2)

    conf_threshold = 0.5
    in_drawing = [False] * len(items)
    in_image = [False] * len(items)
    in_table = [False] * len(items)
    other_idxs: List[int] = []

    for i, r in enumerate(rects):
        if is_inside_any(r, image_rects, overlap_thr=0.15):
            in_image[i] = True
            continue
        if table_rect is not None and rect_overlap_ratio(r, table_rect) >= 0.20:
            in_table[i] = True
            continue
        if is_inside_any(r, drawing_rects, overlap_thr=0.15):
            in_drawing[i] = True
            continue
        other_idxs.append(i)

    results: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        x, y, w, h = rects[idx]
        region_name = "image" if in_image[idx] else ("table" if in_table[idx] else ("drawing" if in_drawing[idx] else "other"))

        prefer_dark = (region_name == "table")
        bgr, color_reason = estimate_text_color_bgr_strict(
            image_bgr, [x, y, w, h], prefer_dark_text=prefer_dark, region_name=region_name
        )
        est_rgb = [bgr[2], bgr[1], bgr[0]]
        contrast_rgb = list(pick_contrast_text_color_rgb(image_bgr, [x, y, w, h]))
        is_bold = estimate_is_bold(image_bgr, [x, y, w, h])

        rec = {
            "id": idx,
            "original_text": normalize_text_general(it.text),
            "confidence": it.conf,
            "bbox": it.bbox,
            "rect_xywh": [x, y, w, h],
            "region": region_name,
            "group_id": None,
            "action": "skipped",
            "translated_text": "",
            "reason": "",
            "group_translated_text": "",
            "group_render_rect_xywh": None,
            "text_color_bgr": [bgr[0], bgr[1], bgr[2]],
            "text_color_rgb": est_rgb,
            "best_text_color_rgb": contrast_rgb,
            "text_color_mode": "estimated",
            "color_reason": color_reason,
            "render_rect_xywh": [x, y, w, h],
            "align": "center",
            "is_bold": is_bold,
        }
        results.append(rec)

    for i in range(len(items)):
        if in_image[i]:
            results[i]["reason"] = "image_region_protect" if items[i].conf >= conf_threshold else "low_confidence"

    if table_cells:
        for i in range(len(items)):
            if not in_table[i]:
                continue
            r = tuple(rects[i])
            if rect_is_inside_any_cell(r, table_cells, overlap_thr=0.30):
                results[i]["reason"] = "table_handled_by_cells_skip_duplicate"
                results[i]["action"] = "skipped"

    next_id = len(results)

    if table_cells:
        for ci, c in enumerate(table_cells):
            cell_ocr = table_cell_ocr_results[ci]
            x, y, w, h = c["rect_xywh"]

            grouped = cell_ocr.get("groups") or []

            for sub in grouped:
                src = normalize_text_general(sub["text"])
                ocr_conf = float(sub["confidence"])
                text_union_rect = sub["rect_xywh"] if sub.get("rect_xywh") else [x, y, w, h]
                align = estimate_alignment_in_cell([x, y, w, h], text_union_rect)

                bgr, color_reason = estimate_text_color_bgr_strict(
                    image_bgr, text_union_rect, prefer_dark_text=True, region_name="table"
                )
                est_rgb = [bgr[2], bgr[1], bgr[0]]
                contrast_rgb = list(pick_contrast_text_color_rgb(image_bgr, text_union_rect))
                is_bold = estimate_is_bold(image_bgr, text_union_rect)

                rec = {
                    "id": next_id,
                    "original_text": src,
                    "confidence": float(ocr_conf),
                    "bbox": None,
                    "rect_xywh": [x, y, w, h],
                    "region": "table",
                    "group_id": None,
                    "action": "skipped",
                    "translated_text": "",
                    "reason": "",
                    "group_translated_text": "",
                    "group_render_rect_xywh": None,
                    "text_color_bgr": [bgr[0], bgr[1], bgr[2]],
                    "text_color_rgb": est_rgb,
                    "best_text_color_rgb": contrast_rgb,
                    "text_color_mode": "estimated",
                    "color_reason": color_reason,
                    "render_rect_xywh": text_union_rect,
                    "align": align,
                    "is_bold": is_bold,
                    "table_cell": {
                        "ri": c.get("ri"),
                        "ci": c.get("ci"),
                        "edge": {
                            "top": c.get("top_ratio"),
                            "bot": c.get("bot_ratio"),
                            "left": c.get("left_ratio"),
                            "right": c.get("right_ratio"),
                        }
                    }
                }
                next_id += 1

                if not src.strip():
                    rec["reason"] = "empty"
                    results.append(rec)
                    continue

                if is_measurement_or_unit_token(src.strip()):
                    rec["action"] = "translated"
                    rec["translated_text"] = src.strip()
                    rec["reason"] = "unit_keep"
                    results.append(rec)
                    continue

                if rec["confidence"] < conf_threshold and len(src.strip()) < 3:
                    rec["reason"] = "low_confidence"
                    results.append(rec)
                    continue

                if not should_translate_in_table(src):
                    rec["reason"] = "filtered_table"
                    results.append(rec)
                    continue

                zh, reason = translate_one(src, translator, cache, glossary)
                if zh is None:
                    rec["reason"] = reason
                    results.append(rec)
                    continue

                rec["translated_text"] = zh
                rec["action"] = "translated"
                rec["reason"] = reason
                results.append(rec)

    def handle_table_box(i: int):
        if items[i].conf < conf_threshold:
            src0 = normalize_text_general((items[i].text or "").strip())
            if len(src0) < 3:
                results[i]["reason"] = "low_confidence"
                return

        x, y, w, h = rects[i]
        src = normalize_text_general((items[i].text or "").strip())

        if not src:
            results[i]["reason"] = "empty"
            return

        results[i]["align"] = estimate_alignment_in_cell([x, y, w, h], [x, y, w, h])

        if is_measurement_or_unit_token(src):
            results[i]["action"] = "translated"
            results[i]["translated_text"] = src
            results[i]["reason"] = "unit_keep"
            return

        if table_rect is not None and box_crosses_grid_lines(region["debug"]["grid"], [x, y, w, h], min_line_pixels=40):
            if len(src) > 28 and table_split_mode == "local_append":
                new_boxes = local_ocr_split_table_box(image_bgr, [x, y, w, h], lang=ocr_lang, pad=2, min_boxes=2)
                if new_boxes:
                    results[i]["reason"] = "table_cross_grid_local_append_parent_skipped"
                    results[i]["action"] = "skipped"
                    nonlocal_next = len(results)
                    for nb in new_boxes:
                        rx, ry, rw, rh = nb["rect_xywh"]
                        bgr2, color_reason2 = estimate_text_color_bgr_strict(
                            image_bgr, [rx, ry, rw, rh], prefer_dark_text=True, region_name="table"
                        )
                        est_rgb2 = [bgr2[2], bgr2[1], bgr2[0]]
                        contrast_rgb2 = list(pick_contrast_text_color_rgb(image_bgr, [rx, ry, rw, rh]))
                        results.append({
                            "id": nonlocal_next,
                            "original_text": nb["original_text"],
                            "confidence": nb["confidence"],
                            "bbox": None,
                            "rect_xywh": [rx, ry, rw, rh],
                            "region": "table",
                            "group_id": None,
                            "action": "skipped",
                            "translated_text": "",
                            "reason": "table_local_child",
                            "group_translated_text": "",
                            "group_render_rect_xywh": None,
                            "text_color_bgr": [bgr2[0], bgr2[1], bgr2[2]],
                            "text_color_rgb": est_rgb2,
                            "best_text_color_rgb": contrast_rgb2,
                            "text_color_mode": "estimated",
                            "color_reason": color_reason2,
                            "render_rect_xywh": [rx, ry, rw, rh],
                            "align": "left" if len(nb["original_text"]) >= 18 else estimate_alignment_in_cell([x, y, w, h], [rx, ry, rw, rh]),
                            "is_bold": estimate_is_bold(image_bgr, [rx, ry, rw, rh]),
                        })
                        nonlocal_next += 1
                    return
            elif len(src) > 28 and table_split_mode == "skip_big":
                results[i]["reason"] = "table_cross_grid_skip_big"
                results[i]["action"] = "skipped"
                return

        if not should_translate_in_table(src):
            results[i]["reason"] = "filtered_table"
            return

        zh, reason = translate_one(src, translator, cache, glossary)
        if zh is None:
            results[i]["reason"] = reason
            return

        results[i]["translated_text"] = zh
        results[i]["action"] = "translated"
        results[i]["reason"] = reason
        results[i]["render_rect_xywh"] = [x, y, w, h]

    if table_rect is not None:
        for i in range(len(items)):
            if not in_table[i]:
                continue
            if results[i]["region"] != "table":
                continue
            if results[i]["reason"] == "table_handled_by_cells_skip_duplicate":
                continue

            if table_cells:
                if rect_is_inside_any_cell(tuple(rects[i]), table_cells, overlap_thr=0.30):
                    continue
                handle_table_box(i)
            else:
                handle_table_box(i)

    for r in results:
        if r.get("region") != "table":
            continue
        if r.get("reason") != "table_local_child":
            continue
        if r.get("confidence", 1.0) < conf_threshold and len((r.get("original_text") or "").strip()) < 3:
            r["reason"] = "low_confidence"
            continue
        src = normalize_text_general((r.get("original_text") or "").strip())
        if is_measurement_or_unit_token(src):
            r["action"] = "translated"
            r["translated_text"] = src
            r["reason"] = "unit_keep"
            continue
        if not should_translate_in_table(src):
            r["reason"] = "filtered_table"
            continue
        zh, reason = translate_one(src, translator, cache, glossary)
        if zh is None:
            r["reason"] = reason
            continue
        r["translated_text"] = zh
        r["action"] = "translated"
        r["reason"] = reason

    def translate_paragraphs(idxs: List[int], group_tag: str, debug_path: str):
        candidates: List[int] = []
        for i in idxs:
            if items[i].conf < conf_threshold:
                results[i]["reason"] = "low_confidence"
                continue
            src = normalize_text_general((items[i].text or "").strip())
            if not should_translate_default(src):
                results[i]["reason"] = "filtered"
                continue
            candidates.append(i)

        blocks = cluster_items_into_blocks(rects, candidates)

        paragraphs: List[List[int]] = []
        for blk in blocks:
            paragraphs.extend(group_items_into_paragraphs(
                rects=rects,
                idxs=blk,
                y_line_tol=0.70,
                max_vertical_gap_factor=1.50,
                min_x_overlap=0.18,
            ))

        dbg = image_bgr.copy()
        for pid, pg in enumerate(paragraphs):
            group_rect = rect_union_xywh([rects[j] for j in pg])
            gx1, gy1, gw, gh = group_rect
            gx2, gy2 = gx1 + gw, gy1 + gh
            color = (0, 165, 255) if group_tag == "drawing" else (255, 0, 255)
            cv2.rectangle(dbg, (gx1, gy1), (gx2, gy2), color, 2)
            cv2.putText(dbg, f"{group_tag.upper()}_P{pid}", (gx1, max(0, gy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if debug:
            cv2.imwrite(debug_path, dbg)

        for pid, pg in enumerate(paragraphs):
            group_key = f"{group_tag}_p{pid}"
            order = sorted(pg, key=lambda j: (rects[j][1], rects[j][0]))
            src_lines = [normalize_text_general((items[j].text or "").strip()) for j in order]
            group_rect = rect_union_xywh([rects[j] for j in order])

            merged_lines: List[str] = []
            global_mask_map = {}
            mask_offset = 0

            # 1. 遍历所有行，进行 Masking
            for s in src_lines:
                s2 = s
                if glossary:
                    s2, m_map = glossary.apply_masking(s2, mask_offset)
                    global_mask_map.update(m_map)
                    mask_offset += len(m_map)
                s2 = normalize_text_general(s2)
                merged_lines.append(s2)

            # 将带有 <m id="..."> 的文本合并成一个长句
            merged_key = " ".join([" ".join((ln or "").split()) for ln in merged_lines if (ln or "").strip()]).strip()

            log_group_event(group_log_path, {
                "event": "paragraph_start",
                "group": group_key,
                "group_tag": group_tag,
                "pid": pid,
                "order_ids": order,
                "src_lines": src_lines,
                "merged": merged_key,
                "mode": "merged_translate",
                "group_rect_xywh": group_rect,
            })

            zh = None
            batch_reason = ""
            batch_debug: Dict[str, Any] = {"merged": merged_key, "src_lines": src_lines, "mode": "merged_translate"}

            if merged_key:
                # 2. 用带有 Mask 的字符串去查缓存，这样可以复用翻译结果
                c = cache.get(merged_key)
                if c is not None and not is_suspicious_translation(merged_key, c) and not is_bad_cached_translation(merged_key, c):
                    zh = c
                    batch_reason = "cache_hit_merged"
                    batch_debug["raw_translation"] = zh
                else:
                    # 3. 如果没命中缓存，直接调用翻译器（因为已经 Mask 过了，不需要再调用 translate_group_merged_safe）
                    try:
                        zh_raw = translator.translate(merged_key)
                        zh_raw = normalize_text_general(zh_raw)
                        batch_debug["raw_translation"] = zh_raw
                        if zh_raw and not is_suspicious_translation(merged_key, zh_raw):
                            cache.set(merged_key, zh_raw)
                            zh = zh_raw
                            batch_reason = "translated_group_merged"
                        else:
                            batch_reason = "bad_translation"
                    except Exception as e:
                        batch_reason = f"group_translate_error:{type(e).__name__}:{e}"
                        batch_debug["error"] = str(e)
            else:
                batch_reason = "empty_group"

            # 4. 翻译完成后，进行 Unmask 还原
            if zh and glossary and global_mask_map:
                zh = glossary.unmask(zh, global_mask_map)

            log_group_event(group_log_path, {
                "event": "paragraph_batch_result",
                "group": group_key,
                "reason": batch_reason,
                "debug": batch_debug,
                "order_ids": order,
                "group_rect_xywh": group_rect,
            })

            bold_votes = [results[j].get("is_bold", False) for j in order]
            group_bold = sum(1 for v in bold_votes if v) >= max(1, len(bold_votes) // 2)

            for j in order:
                results[j]["group_id"] = group_key
                if results[j]["region"] in ("drawing", "other"):
                    results[j]["translated_text"] = ""
                    results[j]["action"] = "skipped"
                    results[j]["reason"] = "group_member"

            anchor = order[0]
            if zh:
                results[anchor]["action"] = "translated"
                results[anchor]["reason"] = batch_reason
                results[anchor]["group_translated_text"] = zh
                results[anchor]["group_render_rect_xywh"] = group_rect
                results[anchor]["is_bold"] = group_bold
            else:
                results[anchor]["reason"] = batch_reason

    drawing_idxs = [i for i in range(len(items)) if in_drawing[i]]
    translate_paragraphs(drawing_idxs, "drawing", "output/debug_drawing_paragraphs.png")
    translate_paragraphs(other_idxs, "other", "output/debug_other_paragraphs.png")

    cache.save()

    translated_bgr = render_translation_on_image(
        image_bgr=image_bgr,
        results=results,
        font_path=font_path,
        bold_font_path=bold_font_path,
        cover_color_bgr=(255, 255, 255),
    )

    translated_bgr = overlay_table_grid_lines(
        base_bgr=translated_bgr,
        grid_mask=region["debug"]["grid"],
        table_rect=table_rect,
        line_color_bgr=(0, 0, 0),
        alpha=0.65,
        dilate_iter=1,
    )

    cv2.imwrite(out_image_path, translated_bgr)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {out_image_path}")
    print(f"Saved: {out_json_path}")
    if out_debug_path:
        print(f"Saved: {out_debug_path}")
    if debug:
        print("Saved: output/debug_drawing_paragraphs.png")
        print("Saved: output/debug_other_paragraphs.png")
        print("Saved: output/debug_detect_*.png")
    if debug and table_cells_debug:
        print("Saved: output/debug_tablecell_*.png")
    if debug and table_cells:
        print("Saved: output/debug_table_cells_overlay.png")
    print(f"Table rect: {table_rect}")
    print(f"Photo rects: {image_rects}")
    print(f"Drawing rects: {drawing_rects}")
    print(f"Cache: {cache_path}")
    print(f"Group log: {group_log_path}")
    print(f"table_split_mode: {table_split_mode}")
    print(f"Detected table cells: {len(table_cells)}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--ocr_lang", default="en")
    p.add_argument("--translator", default="dummy", choices=["dummy", "deepl"])
    p.add_argument("--deepl_api_key", default=None)
    p.add_argument("--cache", default="output/translation_cache.json")
    p.add_argument("--glossary", default="assets/glossary_fashion_v2.json")
    p.add_argument("--font", default="assets/fonts/SourceHanSansSC-Regular.otf")
    p.add_argument("--bold_font", default="assets/fonts/SourceHanSansSC-Bold.otf")
    p.add_argument("--out_image", default="output/translated.png")
    p.add_argument("--out_json", default="output/result.json")
    p.add_argument("--out_debug", default="output/debug_regions.png")
    p.add_argument("--debug", action="store_true")

    p.add_argument(
        "--table_split_mode",
        default="local_append",
        choices=["skip_big", "local_append"],
        help="How to handle table OCR boxes that cross grid lines (fallback mode)."
    )

    args = p.parse_args()

    main(
        image_path=args.image,
        out_image_path=args.out_image,
        out_json_path=args.out_json,
        out_debug_path=args.out_debug,
        translator_name=args.translator,
        deepl_api_key=args.deepl_api_key,
        cache_path=args.cache,
        glossary_path=args.glossary,
        font_path=args.font,
        bold_font_path=args.bold_font,
        ocr_lang=args.ocr_lang,
        table_split_mode=args.table_split_mode,
        debug=args.debug,
    )