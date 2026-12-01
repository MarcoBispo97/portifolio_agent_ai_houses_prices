"""Chave do cache do preditor e do agente: muda com a gold e com o código."""

import os
import time

import recursos


def test_mudar_o_codigo_muda_a_versao_do_app(tmp_path, monkeypatch):
    (tmp_path / "textos").mkdir()
    arquivo = tmp_path / "agente.py"
    arquivo.write_text("# código", encoding="utf-8")
    monkeypatch.setattr(recursos, "PASTA_SRC", tmp_path)
    monkeypatch.setattr(recursos, "versao_da_gold", lambda: 1000.0)
    antes = recursos.versao_do_app()

    depois_do_pull = time.time() + 60
    os.utime(arquivo, (depois_do_pull, depois_do_pull))  # git pull sem reiniciar o processo
    assert recursos.versao_do_app() == depois_do_pull > antes


def test_retreinar_tambem_muda_a_versao_do_app(tmp_path, monkeypatch):
    monkeypatch.setattr(recursos, "PASTA_SRC", tmp_path)
    monkeypatch.setattr(recursos, "versao_da_gold", lambda: 5e9)
    assert recursos.versao_do_app() == 5e9
