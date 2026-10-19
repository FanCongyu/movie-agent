"""Optional local UI acceptance; requires playwright and an installed Chrome."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--write-docs", action="store_true")
    args = parser.parse_args()
    output = Path("tmp/browser")
    output.mkdir(parents=True, exist_ok=True)
    base = args.url
    with urlopen(base + "/api/analysis/runs") as response:
        runs = json.load(response)
    run = next(row for row in runs if row["status"] == "SUCCEEDED" and row.get("manifest_sha256"))
    run_id = run["run_id"]
    uid = None
    for offset in range(0, 6040, 100):
        with urlopen(base + f"/api/analysis/runs/{run_id}/samples?kind=profiles&offset={offset}&limit=100") as response:
            profiles = json.load(response)["records"]
        uid = next((row["user_id"] for row in profiles if row["status"] == "AVAILABLE"), None)
        if uid is not None:
            break
    assert uid is not None, "没有训练期历史充足用户"
    errors, checks = [], {}

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base, wait_until="networkidle")
        page.get_by_role("heading", name="从评分事件到偏好画像").wait_for()
        page.get_by_role("heading", name="分类：锁定参数后的最终测试").wait_for()
        assert "0.7513" in page.locator("main").inner_text()
        checks["real_full_report_rendered"] = True
        assert page.locator(".projection-image").count() == 2
        assert page.locator(".projection-image").evaluate_all("images => images.every(i => i.complete && i.naturalWidth > 0)")
        checks["two_real_svg_charts_loaded"] = True

        question = page.get_by_role("textbox", name="分析问题")
        button = page.get_by_role("button", name="查询实际结果", exact=True)
        question.fill("预测用户 1 对电影 1193 是否会给高分，比较两种分类算法")
        button.click()
        page.locator(".query-result table tbody tr").nth(1).wait_for()
        assert "predict_high_score_lr" in page.locator(".query-result").inner_text()
        checks["default_prediction_calls_two_tools"] = True

        page.get_by_label("指定算法", exact=True).select_option("decision_tree")
        button.click()
        page.wait_for_function("document.querySelectorAll('.query-result table tbody tr').length === 1")
        checks["selected_classifier_is_independent"] = True

        page.get_by_label("指定算法", exact=True).select_option("")
        question.fill(f"用户 {uid} 属于哪个偏好群体？")
        button.click()
        page.wait_for_function("document.querySelectorAll('.query-result .membership-table tbody tr').length === 2")
        checks["user_cluster_query_has_two_memberships"] = True

        question.fill(f"用 PCA 将画像压缩到 2 维，显示用户 {uid} 坐标")
        button.click()
        page.locator(".query-result .scatter circle").wait_for()
        assert "19 → 2 维" in page.locator(".query-result").inner_text()
        checks["natural_dimension_override_recomputed"] = True

        question.fill("预测用户 999999 对电影 1193 是否会给高分")
        button.click()
        page.locator('[role="alert"]').wait_for()
        assert "未知" in page.locator('[role="alert"]').inner_text()
        assert page.locator(".query-result").count() == 0
        checks["unknown_id_shows_error_without_stale_prediction"] = True

        question.fill("还有哪些问题无法验证？")
        button.click()
        page.locator(".query-result").wait_for()
        assert "PPT" in page.locator(".query-result").inner_text()
        checks["evidence_followup_uses_recorded_limitations"] = True

        page.get_by_role("button", name="查看全体二维图", exact=True).click()
        page.wait_for_function("document.querySelectorAll('.query-result .scatter').length === 2")
        count = page.locator(".query-result .scatter circle").count()
        assert count > 10000
        checks["all_user_projection_points"] = count
        page.locator(".query-result").screenshot(path=str(output / "iteration2-projection.png"))
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(output / "iteration2-overview.png"))
        page.screenshot(path=str(output / "iteration2-desktop.png"), full_page=True)

        with page.expect_download() as download_info:
            page.get_by_role("link", name="下载报告与图表 ↓", exact=True).click()
        download = download_info.value
        assert download.failure() is None
        download.save_as(output / "iteration2-results.zip")
        checks["real_report_download"] = (output / "iteration2-results.zip").stat().st_size

        page.get_by_role("button", name="迭代一 · 数据治理", exact=True).click()
        page.get_by_role("textbox", name="数据治理请求").wait_for()
        checks["iteration1_workspace_available"] = True
        page.get_by_role("button", name="迭代二 · 分类、聚类与降维", exact=True).click()
        page.get_by_role("heading", name="分类：锁定参数后的最终测试").wait_for()
        page.set_viewport_size({"width": 390, "height": 844})
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(output / "iteration2-mobile-overview.png"))
        page.screenshot(path=str(output / "iteration2-mobile.png"), full_page=True)
        checks["mobile_no_horizontal_overflow"] = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert checks["mobile_no_horizontal_overflow"]
        assert not errors, errors
        checks["javascript_errors"] = errors
        browser.close()
    result = {"run_id": run_id, "url": base, "checks": checks}
    (output / "browser-check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_docs:
        Path("docs/iteration2-browser-check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
