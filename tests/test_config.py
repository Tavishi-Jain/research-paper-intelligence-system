from src.config import Settings


def test_settings_load_dotenv_without_overriding_process_environment(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_API_KEY=dotenv-secret\n"
        "GROQ_MODEL=model-from-file\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("src.config.ENV_FILE", env_file)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "model-from-process")

    settings = Settings.from_env()

    assert settings.groq_api_key == "dotenv-secret"
    assert settings.groq_model == "model-from-process"
