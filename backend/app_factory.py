import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, send_from_directory

from backend.api.chat import chat_bp
from backend.api.files import files_bp
from backend.config import load_settings
from backend.storage.sqlite_repo import SQLiteRepo


def create_app() -> Flask:
    load_dotenv()
    settings = load_settings()

    app = Flask(
        __name__,
        template_folder=os.path.join("..", "frontend", "templates"),
        static_folder=os.path.join("..", "frontend", "static"),
    )
    app.config["SETTINGS"] = settings

    os.makedirs(settings.uploads_dir, exist_ok=True)
    os.makedirs(settings.indexes_dir, exist_ok=True)
    os.makedirs(os.path.dirname(settings.sqlite_path), exist_ok=True)

    repo = SQLiteRepo(settings.sqlite_path)
    repo.init_schema()
    app.config["REPO"] = repo

    app.register_blueprint(files_bp, url_prefix="/api")
    app.register_blueprint(chat_bp, url_prefix="/api")

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/assets/<path:filename>")
    def assets(filename: str):
        repo_root = os.path.abspath(os.path.join(app.root_path, ".."))
        assets_dir = os.path.join(repo_root, "assets")
        return send_from_directory(assets_dir, filename)

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "sqlite_path": settings.sqlite_path,
                "uploads_dir": settings.uploads_dir,
                "indexes_dir": settings.indexes_dir,
            }
        )

    return app

