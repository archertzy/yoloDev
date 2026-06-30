import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AdminStaticAuthTests(unittest.TestCase):
    def test_admin_page_toggles_login_and_console_by_auth_state(self):
        admin_html = (PROJECT_ROOT / "app" / "static" / "admin.html").read_text(encoding="utf-8")
        admin_css = (PROJECT_ROOT / "app" / "static" / "admin.css").read_text(encoding="utf-8")
        admin_js = (PROJECT_ROOT / "app" / "static" / "admin.js").read_text(encoding="utf-8")

        self.assertIn('id="loginScreen"', admin_html)
        self.assertIn('id="consoleShell"', admin_html)
        self.assertIn('class="login-backdrop"', admin_html)
        self.assertIn('class="login-mark"', admin_html)
        self.assertIn('class="login-field"', admin_html)
        self.assertIn("login-form", admin_html)
        self.assertIn(".hidden", admin_css)
        self.assertIn(".login-backdrop", admin_css)
        self.assertIn(".login-screen::before", admin_css)
        self.assertIn("clip-path: polygon", admin_css)
        self.assertIn(".login-mark", admin_css)
        self.assertIn(".login-field", admin_css)
        self.assertIn('document.querySelector("#loginScreen")', admin_js)
        self.assertIn('document.querySelector("#consoleShell")', admin_js)
        self.assertIn('document.querySelector("#currentUserText")', admin_js)
        self.assertIn('loginScreen.classList.toggle("hidden", Boolean(currentUser))', admin_js)
        self.assertIn('consoleShell.classList.toggle("hidden", !currentUser)', admin_js)
        self.assertIn('currentUserText.textContent = `已登录：${currentUser.nickname || currentUser.username}`', admin_js)
        self.assertIn('currentUserText.textContent = "未登录"', admin_js)

    def test_login_form_overrides_shared_train_form_grid(self):
        admin_css = (PROJECT_ROOT / "app" / "static" / "admin.css").read_text(encoding="utf-8")

        self.assertIn(".train-form.login-form {", admin_css)
        self.assertLess(admin_css.index(".train-form {"), admin_css.index(".train-form.login-form {"))
        self.assertIn("grid-template-columns: 1fr", admin_css[admin_css.index(".train-form.login-form {"):])
        login_input_rule = admin_css[admin_css.index(".login-form .login-field input {"):]
        self.assertIn("width: 100%", login_input_rule)
        self.assertIn("min-width: 0", login_input_rule)

    def test_admin_page_contains_sheep_detection_and_training_views(self):
        admin_html = (PROJECT_ROOT / "app" / "static" / "admin.html").read_text(encoding="utf-8")
        admin_js = (PROJECT_ROOT / "app" / "static" / "admin.js").read_text(encoding="utf-8")

        self.assertIn('data-view="sheep-detect"', admin_html)
        self.assertIn('data-view="sheep-video"', admin_html)
        self.assertIn('data-view="sheep-training"', admin_html)
        self.assertIn('data-view="sheep-datasets"', admin_html)
        self.assertIn('data-view="sheep-models"', admin_html)
        self.assertIn('data-menu-group="cow"', admin_html)
        self.assertIn('data-menu-group="sheep"', admin_html)
        self.assertIn('data-menu-group="system"', admin_html)
        self.assertIn('class="menu-grid"', admin_html)
        self.assertIn(".menu-section", admin_css := (PROJECT_ROOT / "app" / "static" / "admin.css").read_text(encoding="utf-8"))
        self.assertIn('id="view-sheep-detect"', admin_html)
        self.assertIn('id="view-sheep-video"', admin_html)
        self.assertIn('id="view-sheep-training"', admin_html)
        self.assertIn('id="view-sheep-datasets"', admin_html)
        self.assertIn('id="view-sheep-models"', admin_html)
        self.assertIn('src="/sheep/web"', admin_html)
        self.assertIn('src="/annotate?v=', admin_html)
        self.assertIn('src="/sheep/annotate?v=', admin_html)
        self.assertIn('endpoint: "/sheep/detect/video"', admin_js)
        self.assertIn('fetchJson(config.baseUrl ? "/sheep/train/start" : "/train/start"', admin_js)
        self.assertIn('fetchJson(url)', admin_js)
        self.assertIn('const url = config.baseUrl ? "/sheep/dataset/status" : "/dataset/status"', admin_js)
        self.assertIn('loadDatasetManagerSafely(sheepDatasetManager)', admin_js)
        self.assertIn('loadSheepModelsSafely()', admin_js)

    def test_admin_page_uses_neutral_livestock_branding(self):
        admin_html = (PROJECT_ROOT / "app" / "static" / "admin.html").read_text(encoding="utf-8")
        admin_css = (PROJECT_ROOT / "app" / "static" / "admin.css").read_text(encoding="utf-8")
        admin_js = (PROJECT_ROOT / "app" / "static" / "admin.js").read_text(encoding="utf-8")

        self.assertIn("<h1>牧场智能识别管理</h1>", admin_html)
        self.assertIn("<p>牛羊检测管理后台</p>", admin_html)
        self.assertIn('<div class="brand-logo">牧</div>', admin_html)
        self.assertNotRegex(admin_html, r"(?i)yolo")
        self.assertNotRegex(admin_css, r"(?i)yolo")
        self.assertNotRegex(admin_js, r"(?i)yolo")
        self.assertIn('<button type="button" class="menu-item active" data-view="detect">', admin_html)
        self.assertIn('class="menu-group-trigger"', admin_html)
        self.assertIn('class="menu-subtree"', admin_html)
        self.assertIn("login-screen::before", admin_css)
        self.assertIn("clip-path: polygon(0 0, 63% 0, 13% 100%, 0 100%)", admin_css)
        self.assertIn(".login-backdrop", admin_css)
        self.assertIn(".menu-group-trigger", admin_css)
        self.assertIn(".menu-subtree", admin_css)
        self.assertIn("const menuGroupTriggers = document.querySelectorAll", admin_js)

    def test_user_facing_static_pages_do_not_expose_model_family(self):
        static_files = [
            "admin.html",
            "admin.css",
            "admin.js",
            "web.html",
            "web.js",
            "annotate.html",
            "annotate.js",
        ]

        for filename in static_files:
            with self.subTest(filename=filename):
                text = (PROJECT_ROOT / "app" / "static" / filename).read_text(encoding="utf-8")
                self.assertNotRegex(text, r"(?i)yolo")

    def test_admin_page_contains_cow_dataset_manager_view(self):
        admin_html = (PROJECT_ROOT / "app" / "static" / "admin.html").read_text(encoding="utf-8")
        admin_js = (PROJECT_ROOT / "app" / "static" / "admin.js").read_text(encoding="utf-8")

        self.assertIn('data-view="datasets"', admin_html)
        self.assertIn('id="view-datasets"', admin_html)
        self.assertIn('id="createCowDatasetForm"', admin_html)
        self.assertIn('id="cowDatasetList"', admin_html)
        self.assertIn('id="cowSampleGrid"', admin_html)
        self.assertIn('datasets: {title:', admin_js)
        self.assertIn('const cowDatasetManager = {', admin_js)
        self.assertIn('baseUrl: ""', admin_js)
        self.assertIn('fetchJson(`${config.baseUrl}/datasets`', admin_js)
        self.assertIn('ensureDefaultDataset(config)', admin_js)
        self.assertIn('loadDatasetManagerSafely(cowDatasetManager)', admin_js)

    def test_annotation_page_loads_datasets_and_saves_selected_dataset(self):
        annotate_html = (PROJECT_ROOT / "app" / "static" / "annotate.html").read_text(encoding="utf-8")
        annotate_js = (PROJECT_ROOT / "app" / "static" / "annotate.js").read_text(encoding="utf-8")

        self.assertIn('id="datasetInput"', annotate_html)
        self.assertLess(annotate_html.index('class="import-target"'), annotate_html.index('class="file-picker"'))
        self.assertIn("导入到数据集", annotate_html)
        self.assertIn("导入分组", annotate_html)
        self.assertIn('/static/annotate.css?v=', annotate_html)
        self.assertIn('/static/annotate.js?v=', annotate_html)
        self.assertIn('const datasetInput = document.querySelector("#datasetInput")', annotate_js)
        self.assertIn('if (!datasetInput || !splitInput)', annotate_js)
        self.assertIn('fetch(`${apiPrefix}/datasets`', annotate_js)
        self.assertIn('dataset_name: datasetInput.value || "default"', annotate_js)
        self.assertIn('split: splitInput.value || "train"', annotate_js)
        self.assertIn('loadDatasets();', annotate_js)

    def test_cow_model_manager_matches_sheep_actions(self):
        admin_html = (PROJECT_ROOT / "app" / "static" / "admin.html").read_text(encoding="utf-8")
        admin_js = (PROJECT_ROOT / "app" / "static" / "admin.js").read_text(encoding="utf-8")

        self.assertIn('id="activeModel"', admin_html)
        self.assertIn('id="trainingModel"', admin_html)
        self.assertIn('class="model-list managed-model-list" id="modelList"', admin_html)
        self.assertIn('let cowModelsState = {models: [], active_model: "", training_model: ""}', admin_js)
        self.assertIn('const cowModelManager = {', admin_js)
        self.assertIn('baseUrl: ""', admin_js)
        self.assertIn('fetchJson(`${config.baseUrl}/models/activate`', admin_js)
        self.assertIn('fetchJson(`${config.baseUrl}/models/training-base`', admin_js)
        self.assertIn('fetchJson(`${config.baseUrl}/models/rename`', admin_js)


if __name__ == "__main__":
    unittest.main()
