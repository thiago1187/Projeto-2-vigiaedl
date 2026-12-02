"""Testes do cruzamento (junção de leituras, OVTs e EDLs)."""
import numpy as np
import pandas as pd
import pytest

from core import analise as a


def _edl():
    return pd.DataFrame({"edl_id": ["E1"], "tipo": ["Outros"], "x": [0.0], "y": [0.0]})


def _ovt():
    # Distâncias até a EDL: 50, 100, 150, 200, 250, 600 m, e uma OVT sem coordenada.
    return pd.DataFrame({
        "id_ovt": list("ABCDEFG"), "ds": 1, "posicao_validada": [True] * 5 + [False, True],
        "x": [50.0, 100.0, 150.0, 200.0, 250.0, 600.0, np.nan], "y": [0.0] * 6 + [np.nan]})


def test_classificar_ovts_perto_longe_e_sem_posicao():
    oc = a.classificar_ovts(_ovt(), _edl(), raio_m=200)
    assert list(oc["proximidade"]) == ["perto"] * 4 + ["longe"] * 2 + ["sem_posicao"]
    assert oc.loc[0, "edl_mais_proxima"] == "E1" and oc.loc[0, "dist_edl_m"] == pytest.approx(50.0)
    assert pd.isna(oc.loc[6, "edl_mais_proxima"])        # sem posição, sem EDL associada


def _leituras():
    linhas = []
    for id_ovt, base in zip("ABCDEFG", [10, 10, 10, 10, 100, 100, 100]):
        for ciclo in (1, 2, 3):
            linhas.append({"id_ovt": id_ovt, "ds": 1, "ano": 2026, "ciclo": ciclo,
                           "data": pd.Timestamp("2026-01-01") + pd.Timedelta(days=30 * ciclo), "n_ovos": base})
    return pd.DataFrame(linhas)


def test_base_por_ovt_tira_quem_nao_tem_coordenada():
    oc = a.classificar_ovts(_ovt(), _edl(), 200)
    base = a.base_por_ovt(_leituras(), oc)
    assert set(base["id_ovt"]) == set("ABCDEF")            # G não entra
    assert set(base["proximidade"]) == {"perto", "longe"}


def test_apenas_validadas_tira_a_ovt_nao_conferida():
    oc = a.classificar_ovts(_ovt(), _edl(), 200)
    assert "F" in set(a.base_por_ovt(_leituras(), oc)["id_ovt"])
    assert "F" not in set(a.base_por_ovt(_leituras(), oc, apenas_validadas=True)["id_ovt"])


def test_minimo_de_leituras_por_ovt():
    oc = a.classificar_ovts(_ovt(), _edl(), 200)
    l = _leituras()
    l = l[~((l.id_ovt == "A") & (l.ciclo > 1))]            # A fica com 1 leitura
    assert "A" not in set(a.base_por_ovt(l, oc, minimo_leituras=3)["id_ovt"])
    assert "A" in set(a.base_por_ovt(l, oc, minimo_leituras=1)["id_ovt"])


def test_eficacia_sem_corte_nao_calcula_antes_depois():
    oc = a.classificar_ovts(_ovt(), _edl(), 200)
    r = a.eficacia(a.base_por_ovt(_leituras(), oc))
    assert r["did"] is None
    assert r["geral"]["mediana_a"] == 10 and r["geral"]["mediana_b"] == 100    # perto 10, longe 100


def test_eficacia_com_corte_calcula_diferenca_em_diferencas():
    oc = a.classificar_ovts(_ovt(), _edl(), 200)
    l = _leituras()
    depois = l["ciclo"] >= 2
    l.loc[depois & l["id_ovt"].isin(list("ABCD")), "n_ovos"] = 5      # perto cai de 10 para 5 depois do corte
    base = a.base_por_ovt(l, oc, corte="2026-02-15", minimo_leituras=1)
    r = a.eficacia(base)
    assert r["did"]["perto_antes"] == 10 and r["did"]["perto_depois"] == 5
    assert r["did"]["longe_antes"] == 100 and r["did"]["longe_depois"] == 100
    assert r["did"]["did"] == pytest.approx(-5.0)


def test_faixas_de_distancia_incluem_o_limite_de_cima():
    oc = a.classificar_ovts(_ovt(), _edl(), 200)
    f = a.por_faixa_de_distancia(a.base_por_ovt(_leituras(), oc))
    assert list(f["faixa"]) == ["até 100 m", "100–200 m", "200–300 m", "300–500 m", "mais de 500 m"]
    assert list(f["n_ovts"]) == [2, 2, 1, 0, 1]     # 50 e 100 | 150 e 200 | 250 | nenhuma | 600


def test_filtrar_leituras():
    l = _leituras()
    assert len(a.filtrar_leituras(l, ciclos=(2, 3))) == 14
    assert len(a.filtrar_leituras(l, anos=2025)) == 0
    assert len(a.filtrar_leituras(l, ds=2)) == 0 and len(a.filtrar_leituras(l, ds="todos")) == len(l)


def test_corte_proprio_de_cada_ovt_usa_a_data_da_edl_do_raio():
    edl = pd.DataFrame({"edl_id": ["E1", "E2"], "tipo": ["Outros"] * 2, "x": [0.0, 5000.0], "y": [0.0, 0.0]})
    inst = pd.DataFrame({"edl_id": ["E1", "E2"], "data_instalacao": pd.to_datetime(["2026-02-15", "2026-03-15"])})
    ovt = pd.DataFrame({"id_ovt": ["A", "B", "C"], "ds": 1, "posicao_validada": True,
                        "x": [50.0, 5100.0, 2500.0], "y": [0.0, 0.0, 0.0]})     # A perto de E1, B perto de E2, C longe
    oc = a.classificar_ovts(ovt, edl, 200, instalacao=inst)
    assert oc.loc[0, "corte_edl"] == pd.Timestamp("2026-02-15") and oc.loc[1, "corte_edl"] == pd.Timestamp("2026-03-15")
    assert pd.isna(oc.loc[2, "corte_edl"])
    l = pd.DataFrame([{"id_ovt": i, "ds": 1, "ano": 2026, "ciclo": c, "data": pd.Timestamp("2026-01-01") + pd.Timedelta(days=30 * c), "n_ovos": 10}
                      for i in "ABC" for c in (1, 2, 3)])    # datas: 31/01, 02/03, 01/04
    b = a.base_por_ovt(l, oc, corte="2026-03-01", minimo_leituras=1, corte_proprio=True)
    per = b.set_index(["id_ovt", "periodo"]).index
    assert ("A", "antes") in per and ("A", "depois") in per        # A: corte 15/02 -> 31/01 antes; 02/03 e 01/04 depois
    assert ("B", "antes") in per and ("B", "depois") in per        # B: corte 15/03 -> 31/01 e 02/03 antes; 01/04 depois
    assert ("C", "antes") in per and ("C", "depois") in per        # C (longe): corte único 01/03
    n = lambda i, p: int(b[(b.id_ovt == i) & (b.periodo == p)]["n_leituras"].iloc[0])
    assert (n("A", "antes"), n("A", "depois")) == (1, 2)
    assert (n("B", "antes"), n("B", "depois")) == (2, 1)
    assert (n("C", "antes"), n("C", "depois")) == (1, 2)          # 31/01 antes; 02/03 e 01/04 depois do corte único de 01/03


# ------------------------------------------------------------------------- IPO
def _ovt_ipo():
    return pd.DataFrame({"id_ovt": list("AB"), "proximidade": ["perto", "longe"],
                         "posicao_validada": [True, True]})


def test_eficiencia_ipo_usa_a_formula_do_artigo():
    # IPO (%) = armadilhas positivas / ovitrampas inspecionadas × 100.
    leit = pd.DataFrame({"id_ovt": ["A"] * 4 + ["B"] * 4,
                         "n_ovos": [0, 10, 0, 0, 0, 5, 5, 0]})      # A: 1 de 4 · B: 2 de 4
    r = a.eficiencia_ipo(leit, _ovt_ipo(), minimo_inspecoes=4)
    assert r["perto"]["inspecionadas"] == 4 and r["perto"]["positivas"] == 1
    assert r["perto"]["ipo"] == pytest.approx(25.0)
    assert r["longe"]["ipo"] == pytest.approx(50.0)
    assert r["eficiencia_pct"] == pytest.approx(50.0)              # (50 − 25) / 50 × 100
    assert r["aviso"] is None


def test_eficiencia_ipo_ignora_leitura_sem_contagem_e_ovt_sem_posicao():
    leit = pd.DataFrame({"id_ovt": ["A", "A", "A", "C"], "n_ovos": [10, np.nan, 0, 100]})
    ovt = pd.DataFrame({"id_ovt": ["A", "C"], "proximidade": ["perto", "sem_posicao"],
                        "posicao_validada": [True, True]})
    r = a.eficiencia_ipo(leit, ovt, minimo_inspecoes=1)
    assert r["perto"]["inspecionadas"] == 2 and r["perto"]["positivas"] == 1    # o NaN não é inspeção
    assert r["longe"]["inspecionadas"] == 0
    assert np.isnan(r["eficiencia_pct"]) and r["aviso"]


def test_eficiencia_ipo_apenas_validadas_tira_a_ovt_nao_conferida():
    leit = pd.DataFrame({"id_ovt": ["A", "B"], "n_ovos": [0, 10]})
    ovt = pd.DataFrame({"id_ovt": ["A", "B"], "proximidade": ["perto", "perto"],
                        "posicao_validada": [True, False]})
    r = a.eficiencia_ipo(leit, ovt, apenas_validadas=True, minimo_inspecoes=1)
    assert r["perto"]["inspecionadas"] == 1 and r["perto"]["positivas"] == 0
    assert a.eficiencia_ipo(leit, ovt, minimo_inspecoes=1)["perto"]["inspecionadas"] == 2


def _edl_ipo(linhas):
    return pd.DataFrame(linhas)


def test_ipo_por_edl_soma_as_inspecoes_da_zona():
    ovt = pd.DataFrame({"id_ovt": list("ABC"), "x": [50.0, 150.0, 600.0], "y": [0.0] * 3,
                        "posicao_validada": [True] * 3})
    edl = _edl_ipo({"edl_id": ["E1"], "ds": [1], "bairro": ["Bairro"], "tipo": ["Outros"],
                    "x": [0.0], "y": [0.0]})
    leit = pd.DataFrame({"id_ovt": ["A"] * 3 + ["B"] * 2 + ["C"],
                         "n_ovos": [0, 0, 10, 0, 5, 100]})           # A: 1/3 · B: 1/2 · C fica a 600 m
    r = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=4)
    linha = r.iloc[0]
    assert linha["edl"] == "E1" and linha["n_ovts"] == 2
    assert linha["pos"] == 0                                    # linha da EDL na tabela, para o mapa
    assert linha["inspecionadas"] == 5 and linha["positivas"] == 2
    assert linha["ipo"] == pytest.approx(40.0)


def test_ipo_por_edl_pula_estacao_sem_ovt_no_raio_e_com_poucas_inspecoes():
    ovt = pd.DataFrame({"id_ovt": ["A"], "x": [50.0], "y": [0.0], "posicao_validada": [True]})
    edl = _edl_ipo({"edl_id": ["E1", "E2"], "ds": [1, 1], "bairro": ["B", "B"], "tipo": ["Outros"] * 2,
                    "x": [0.0, 5000.0], "y": [0.0, 0.0]})
    leit = pd.DataFrame({"id_ovt": ["A", "A"], "n_ovos": [0, 10]})
    r = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=10)
    assert r.empty and "ipo" in r.columns                          # E1: 2 inspeções · E2: nenhuma OVT


def test_ipo_por_edl_ovt_no_raio_das_duas_conta_nas_duas():
    ovt = pd.DataFrame({"id_ovt": ["A"], "x": [50.0], "y": [0.0], "posicao_validada": [True]})
    edl = _edl_ipo({"edl_id": ["E1", "E2"], "ds": [1, 1], "bairro": ["B", "B"], "tipo": ["Outros"] * 2,
                    "x": [0.0, 100.0], "y": [0.0, 0.0]})            # A fica a 50 m das duas
    leit = pd.DataFrame({"id_ovt": ["A", "A"], "n_ovos": [0, 10]})
    r = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=1)
    assert len(r) == 2 and (r["inspecionadas"] == 2).all() and (r["ipo"] == 50.0).all()


def test_ipo_por_edl_ordena_do_menor_para_o_maior():
    ovt = pd.DataFrame({"id_ovt": list("AB"), "x": [50.0, 5000.0], "y": [0.0, 0.0],
                        "posicao_validada": [True] * 2})
    edl = _edl_ipo({"edl_id": ["E1", "E2"], "ds": [1, 1], "bairro": ["B", "B"], "tipo": ["Outros"] * 2,
                    "x": [0.0, 5000.0], "y": [0.0, 0.0]})
    leit = pd.DataFrame({"id_ovt": ["A"] * 4 + ["B"] * 4,
                         "n_ovos": [0, 0, 0, 0, 10, 10, 10, 10]})    # E1: 0% · E2: 100%
    r = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=1)
    assert list(r["edl"]) == ["E1", "E2"]
    assert list(r["pos"]) == [0, 1]                             # a ordenação não embaralha a ligação com a tabela


def test_ipo_por_edl_codigo_repetido_ou_vazio_vira_a_posicao():
    ovt = pd.DataFrame({"id_ovt": ["A"], "x": [50.0], "y": [0.0], "posicao_validada": [True]})
    edl = _edl_ipo({"edl_id": ["E1", "E1", "", "E2"], "ds": 1, "bairro": "B", "tipo": "Outros",
                    "x": [0.0, 10.0, 20.0, 30.0], "y": [0.0] * 4})  # código repetido e vazio no cadastro
    leit = pd.DataFrame({"id_ovt": ["A", "A"], "n_ovos": [0, 10]})
    r = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=1)
    assert set(r["edl"]) == {"EDL 1", "EDL 2", "EDL 3", "E2"}


# --------------------------------------------------- resultado: dentro × fora do raio
def _cenario_resultado():
    """3 OVTs a 50–70 m da EDL e uma a 5000 m, para montar dentro e fora."""
    ovt = pd.DataFrame({"id_ovt": list("ABCD"), "x": [50.0, 60.0, 70.0, 5000.0], "y": [0.0] * 4,
                        "posicao_validada": [True] * 4})
    edl = _edl_ipo({"edl_id": ["E1"], "ds": [1], "bairro": ["B"], "tipo": ["Outros"], "x": [0.0], "y": [0.0]})
    return ovt, edl


def test_ipo_por_edl_resultado_queda_compara_com_fora_do_raio():
    ovt, edl = _cenario_resultado()
    # dentro: 5 de 15 positivas (33,3%) · fora: 16 de 20 (80%) → −46,7 p.p. → queda
    leit = pd.DataFrame({"id_ovt": ["A"] * 5 + ["B"] * 5 + ["C"] * 5 + ["D"] * 20,
                         "n_ovos": [0] * 10 + [10] * 5 + [10] * 16 + [0] * 4})
    r = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=10)
    linha = r.iloc[0]
    assert {"ipo_fora", "dif_pp", "resultado"} <= set(r.columns)
    assert linha["resultado"] == "queda"
    assert linha["ipo"] == pytest.approx(100 / 3)
    assert linha["ipo_fora"] == pytest.approx(80.0)
    assert linha["dif_pp"] == pytest.approx(100 / 3 - 80)


def test_ipo_por_edl_resultado_alta_e_estavel():
    ovt, edl = _cenario_resultado()
    # dentro 80% (12 de 15) e fora 33,3% (5 de 15) → +46,7 → alta
    alta = pd.DataFrame({"id_ovt": ["A"] * 5 + ["B"] * 5 + ["C"] * 5 + ["D"] * 15,
                         "n_ovos": [10] * 10 + [10, 10, 0, 0, 0] + [10] * 5 + [0] * 10})
    assert a.ipo_por_edl(alta, ovt, edl, raio_m=200).iloc[0]["resultado"] == "alta"
    # dentro 53,3% (8 de 15) e fora 53,3% (8 de 15) → diferença 0 → estável
    estavel = pd.DataFrame({"id_ovt": ["A"] * 5 + ["B"] * 5 + ["C"] * 5 + ["D"] * 15,
                            "n_ovos": [10, 10, 10, 0, 0, 10, 10, 0, 0, 0, 10, 10, 10, 0, 0]
                                      + [10] * 8 + [0] * 7})
    assert a.ipo_por_edl(estavel, ovt, edl, raio_m=200).iloc[0]["resultado"] == "estavel"


def test_ipo_por_edl_insuficiente_mesmo_com_muitas_inspecoes_se_tiver_poucos_ovts():
    ovt, edl = _cenario_resultado()
    # só 2 OVTs no raio (20 inspeções) e diferença grande: ainda assim não dá para comparar
    leit = pd.DataFrame({"id_ovt": ["A"] * 10 + ["B"] * 10 + ["D"] * 20,
                         "n_ovos": [0] * 10 + [10] * 10 + [10] * 20})
    r = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=10)
    assert r.iloc[0]["resultado"] == "insuficiente" and r.iloc[0]["n_ovts"] == 2


def test_ipo_por_edl_manter_insuficientes_devolve_todas_as_edl():
    ovt = pd.DataFrame({"id_ovt": ["A", "D"], "x": [50.0, 5000.0], "y": [0.0, 0.0],
                        "posicao_validada": [True, True]})
    edl = _edl_ipo({"edl_id": ["E1", "E2"], "ds": [1, 1], "bairro": ["B", "B"], "tipo": ["Outros"] * 2,
                    "x": [0.0, 10000.0], "y": [0.0, 0.0]})      # E1 pega a A; E2 não pega nenhuma
    leit = pd.DataFrame({"id_ovt": ["A", "A"] + ["D"] * 20, "n_ovos": [10, 0] + [10] * 10 + [0] * 10})
    assert a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=10).empty   # padrão: fora as duas
    tudo = a.ipo_por_edl(leit, ovt, edl, raio_m=200, minimo_inspecoes=10,
                         manter_insuficientes=True)
    assert len(tudo) == 2 and set(tudo["resultado"]) == {"insuficiente"}
    e2 = tudo.set_index("edl").loc["E2"]
    assert e2["ipo"] != e2["ipo"] and e2["n_ovts"] == 0          # sem OVT no raio: sem IPO
