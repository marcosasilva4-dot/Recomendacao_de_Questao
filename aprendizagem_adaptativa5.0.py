import collections
import collections.abc
import os
import sys
from typing import Optional, Tuple

# =========================================================================
# 1. PATCHES DE COMPATIBILIDADE (PYTHON 3.14 / SCIPY / GENSIM)
# =========================================================================
if not hasattr(collections, "Mapping"):
    collections.Mapping = collections.abc.Mapping

import numpy as np
import scipy.linalg
import scipy.special


class _LegacyLinalg:
    triu = staticmethod(np.triu)
    tril = staticmethod(np.tril)


sys.modules["scipy.linalg.basic"] = _LegacyLinalg
sys.modules["scipy.linalg.special_matrices"] = _LegacyLinalg
sys.modules["scipy.misc"] = type(
    "LegacyMisc", (), {"logsumexp": staticmethod(scipy.special.logsumexp)}
)

import gensim
import gensim.models


class _GenericKeyedVectors:
    def __init__(self, *args, **kwargs):
        pass


setattr(gensim.models, "KeyedVectors", _GenericKeyedVectors)
sys.modules["gensim.models.keyedvectors"] = type(
    "KeyedVectorsModule", (), {"KeyedVectors": _GenericKeyedVectors}
)

# =========================================================================
# 2. IMPORTAÇÕES PRINCIPAIS
# =========================================================================
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from neo4j import Driver, GraphDatabase
from node2vec import Node2Vec
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# =========================================================================
# 3. CONFIGURAÇÕES E CONSTANTES
# =========================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "12345678"

PRIMARY_DATASET = "train_valid_sequences.csv"
FALLBACK_DATASET = "test_window_sequences_quelevel.csv"
MAX_ALUNOS = 377

# =========================================================================
# 4. INGESTÃO DE DADOS E MODELAGEM TOPOLÓGICA NO NEO4J
# =========================================================================
def carregar_dados() -> pd.DataFrame:
    """Localiza e carrega o dataset educacional (XES3G5M) em formato CSV."""
    path = os.path.join(BASE_DIR, PRIMARY_DATASET)

    if not os.path.exists(path):
        path = os.path.join(BASE_DIR, FALLBACK_DATASET)

    print(f">>> Lendo dataset: {path}")
    return pd.read_csv(path)


def processar_e_ingerir_dados(
    driver: Driver, df: pd.DataFrame, max_alunos: int = MAX_ALUNOS
) -> None:
    """Estrutura as interações dos estudantes e realiza a carga em lote no Neo4j."""
    records = []

    for idx, row in df.head(max_alunos).iterrows():
        student_id = f"STUDENT_{idx}"
        q_list = str(row["questions"]).split(",") if pd.notna(row["questions"]) else []
        r_list = str(row["responses"]).split(",") if pd.notna(row["responses"]) else []
        kc_list = (
            str(row["concepts"]).split(",")
            if "concepts" in row and pd.notna(row["concepts"])
            else []
        )

        for step in range(min(len(q_list), len(r_list))):
            kc_val = kc_list[step] if step < len(kc_list) and kc_list[step] else "KC_UNK"
            records.append(
                {
                    "student_id": student_id,
                    "question_id": f"Q_{q_list[step]}",
                    "kc_id": f"KC_{kc_val}",
                    "correct": int(r_list[step]),
                    "seq_step": step,
                }
            )

    queries_init = [
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Student) REQUIRE s.student_id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (q:Question) REQUIRE q.question_id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (k:KC) REQUIRE k.kc_id IS UNIQUE",
        "CREATE INDEX IF NOT EXISTS FOR (i:Interaction) ON (i.sequence_step)",
    ]

    cypher_ingest = """
    UNWIND $batch AS row
    MERGE (s:Student {student_id: row.student_id})
    MERGE (k:KC {kc_id: row.kc_id})
    MERGE (q:Question {question_id: row.question_id})
    MERGE (q)-[:TESTS]->(k)

    CREATE (i:Interaction {correct: row.correct, sequence_step: row.seq_step})
    CREATE (s)-[:PERFORMED]->(i)-[:ON_QUESTION]->(q)

    WITH s, k, row
    MERGE (s)-[m:MASTERS]->(k)
    ON CREATE SET
        m.probability_mastery = CASE WHEN row.correct = 1 THEN 0.7 ELSE 0.3 END,
        m.attempts = 1
    ON MATCH SET
        m.probability_mastery = CASE
            WHEN row.correct = 1 THEN m.probability_mastery + (1.0 - m.probability_mastery) * 0.15
            ELSE m.probability_mastery * 0.85
        END,
        m.attempts = m.attempts + 1
    """

    batch_size = 2000
    with driver.session() as session:
        for query in queries_init:
            session.run(query)
        for i in range(0, len(records), batch_size):
            session.run(cypher_ingest, batch=records[i : i + batch_size])


def inferir_mapa_pre_requisitos(driver: Driver) -> None:
    """Infere relações de pré-requisito (:REQUIRES) a partir de falhas sequenciais."""
    cypher_prereq = """
    MATCH (s:Student)-[:PERFORMED]->(i1:Interaction)-[:ON_QUESTION]->(:Question)-[:TESTS]->(k1:KC)
    MATCH (s)-[:PERFORMED]->(i2:Interaction)-[:ON_QUESTION]->(:Question)-[:TESTS]->(k2:KC)
    WHERE k1 <> k2
      AND i1.sequence_step < i2.sequence_step
      AND i1.correct = 0
      AND i2.correct = 0
    WITH k1, k2, COUNT(DISTINCT s) AS co_occurrences
    WHERE co_occurrences >= 2
    MERGE (k2)-[r:REQUIRES]->(k1)
    SET r.confidence = co_occurrences
    """
    with driver.session() as session:
        session.run(cypher_prereq)


# =========================================================================
# 5. PERFILAMENTO COGNITIVO (NODE2VEC + K-MEANS)
# =========================================================================
def construir_grafo_networkx(driver: Driver, limit: int = MAX_ALUNOS) -> nx.Graph:
    """Extrai um grafo bipartido não-direcionado ponderado do Neo4j para o Node2Vec."""
    query = """
    MATCH (s:Student) WITH s LIMIT $limit
    MATCH (s)-[:PERFORMED]->(i:Interaction)-[:ON_QUESTION]->(q:Question)-[:TESTS]->(k:KC)
    RETURN s.student_id AS student, k.kc_id AS concept, i.correct AS correct
    """
    G = nx.Graph()
    with driver.session() as session:
        for row in session.run(query, limit=limit):
            weight = 1.0 if row["correct"] == 1 else 0.5
            G.add_edge(row["student"], f"KC_{row['concept']}", weight=weight)
    return G


def gerar_embeddings_node2vec(G: nx.Graph, dim: int = 32) -> pd.DataFrame:
    """Gera representações vetoriais (embeddings) dos nós de estudantes via Node2Vec."""
    n2v = Node2Vec(G, dimensions=dim, walk_length=10, num_walks=50, workers=1, quiet=True)
    walks = list(n2v.walks)

    try:
        model = gensim.models.Word2Vec(
            walks, vector_size=dim, window=5, min_count=1, sg=1, workers=1
        )
    except TypeError:
        model = gensim.models.Word2Vec(
            walks, size=dim, window=5, min_count=1, sg=1, workers=1
        )

    st_nodes = [n for n in G.nodes() if str(n).startswith("STUDENT_")] or list(G.nodes())
    embs = {}
    for n in st_nodes:
        if hasattr(model, "wv") and n in model.wv:
            embs[n] = model.wv[n]
        elif n in model:
            embs[n] = model[n]

    return (
        pd.DataFrame.from_dict(embs, orient="index")
        .reset_index()
        .rename(columns={"index": "student_id"})
    )


def atualizar_perfis_node2vec_kmeans(
    driver: Driver, n_clusters: int = 3, limit: int = MAX_ALUNOS
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Agrupa estudantes combinando embeddings topológicos e métricas de desempenho."""
    print(">>> Atualizando Perfis Cognitivos (Node2Vec + K-Means)...")
    grafo = construir_grafo_networkx(driver, limit=limit)
    df_emb = gerar_embeddings_node2vec(grafo)

    query_metrics = """
    MATCH (s:Student) WITH s LIMIT $limit
    OPTIONAL MATCH (s)-[m:MASTERS]->(:KC)
    WITH s, COALESCE(AVG(m.probability_mastery), 0.0) AS media_dominio
    OPTIONAL MATCH (s)-[:PERFORMED]->(i:Interaction)
    RETURN s.student_id AS student_id,
           media_dominio,
           COALESCE(AVG(i.correct), 0.0) AS taxa_acerto
    """
    with driver.session() as session:
        df_met = pd.DataFrame([r.data() for r in session.run(query_metrics, limit=limit)])

    df_merged = pd.merge(df_met, df_emb, on="student_id").fillna(0)
    df_merged.columns = df_merged.columns.astype(str)

    emb_cols = [
        c for c in df_merged.columns if c not in ["student_id", "media_dominio", "taxa_acerto"]
    ]
    X_emb = StandardScaler().fit_transform(df_merged[emb_cols])
    X_met = StandardScaler().fit_transform(df_merged[["taxa_acerto", "media_dominio"]])
    X_combined = np.hstack((X_emb * 1.0, X_met * 50.0))

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df_merged["cluster"] = kmeans.fit_predict(X_combined)

    means = df_merged.groupby("cluster")["taxa_acerto"].mean().sort_values(ascending=False).index
    mapa_perfis = {
        means[0]: "Perfil_Alto_Desempenho",
        means[1]: "Perfil_Medio_Desempenho",
        means[2]: "Perfil_Em_Risco",
    }
    df_merged["nome_cluster"] = df_merged["cluster"].map(mapa_perfis)
    df_merged.loc[df_merged["taxa_acerto"] <= 0.30, "nome_cluster"] = "Perfil_Em_Risco"

    cypher_update = """
    UNWIND $batch AS r
    MATCH (s:Student {student_id: r.student_id})
    SET s.cluster_id = r.cluster,
        s.perfil_cognitivo = r.nome_cluster
    MERGE (p:PerfilCognitivo {nome: r.nome_cluster})
    MERGE (s)-[:PERTENCE_A]->(p)
    """
    batch_records = df_merged[["student_id", "cluster", "nome_cluster"]].to_dict("records")
    with driver.session() as session:
        session.run(cypher_update, batch=batch_records)

    return df_merged, X_combined


# =========================================================================
# 6. MOTOR DE INTERAÇÃO, DIAGNÓSTICO E RECOMENDAÇÃO KNN + ZDP
# =========================================================================
def registrar_resposta_aluno(
    driver: Driver, student_id: str, question_id: str, correct: int, response_time_ms: int
) -> None:
    """Registra uma nova tentativa do estudante e atualiza sua probabilidade de domínio."""
    print(f"\n[INTERAÇÃO] {student_id} -> {question_id} | Resultado: {correct}")
    cypher = """
    MATCH (s:Student {student_id: $student_id})
    MATCH (q:Question {question_id: $question_id})-[:TESTS]->(k:KC)
    OPTIONAL MATCH (s)-[:PERFORMED]->(prev:Interaction)
    WITH s, q, k, COALESCE(MAX(prev.sequence_step), 0) + 1 AS step

    CREATE (i:Interaction {
        correct: $correct,
        sequence_step: step,
        response_time_ms: $response_time_ms
    })
    CREATE (s)-[:PERFORMED]->(i)-[:ON_QUESTION]->(q)

    WITH s, k, $correct AS corr
    MERGE (s)-[m:MASTERS]->(k)
    ON CREATE SET
        m.probability_mastery = CASE WHEN corr = 1 THEN 0.7 ELSE 0.3 END,
        m.attempts = 1
    ON MATCH SET
        m.probability_mastery = CASE
            WHEN corr = 1 THEN m.probability_mastery + (1.0 - m.probability_mastery) * 0.15
            ELSE m.probability_mastery * 0.85
        END,
        m.attempts = m.attempts + 1

    RETURN k.kc_id AS kc, m.probability_mastery AS dom
    """
    with driver.session() as session:
        record = session.run(
            cypher,
            student_id=student_id,
            question_id=question_id,
            correct=correct,
            response_time_ms=response_time_ms,
        ).single()

        if record:
            print(f"  -> Conceito: {record['kc']} | Domínio Atualizado: {record['dom']:.2f}")


def diagnosticar_falha(driver: Driver, student_id: str, target_kc_id: str) -> None:
    """Verifica lacunas nos pré-requisitos exigidos pelo tópico falhado (target -[:REQUIRES]-> prereq)."""
    cypher = """
    MATCH (s:Student {student_id: $student_id}), (target:KC {kc_id: $kc_id})
    OPTIONAL MATCH (target)-[:REQUIRES]->(prereq:KC)
    OPTIONAL MATCH (s)-[m:MASTERS]->(prereq)
    WITH prereq, COALESCE(m.probability_mastery, 0.0) AS dom
    WHERE prereq IS NOT NULL AND dom < 0.6
    RETURN prereq.kc_id AS lacuna, dom
    ORDER BY dom ASC
    """
    with driver.session() as session:
        for lacuna in session.run(cypher, student_id=student_id, kc_id=target_kc_id):
            print(
                f"  [DIAGNÓSTICO] Lacuna de Pré-requisito: {lacuna['lacuna']} "
                f"(Domínio: {lacuna['dom']:.2f})"
            )


def recomendar_proxima_questao_knn(
    driver: Driver, target_student_id: str
) -> Tuple[Optional[str], Optional[str]]:
    """Recomenda questões via vizinhos do mesmo perfil cognitivo respeitando a trava ZDP."""
    cypher_knn = """
    MATCH (target:Student {student_id: $student_id})
    MATCH (neighbor:Student {perfil_cognitivo: target.perfil_cognitivo})
    WHERE neighbor <> target
    MATCH (neighbor)-[:PERFORMED]->(:Interaction {correct: 1})-[:ON_QUESTION]->(q:Question)-[:TESTS]->(k:KC)
    WHERE NOT (target)-[:PERFORMED]->()-[:ON_QUESTION]->(q)
      AND NOT EXISTS {
          MATCH (k)-[:REQUIRES]->(prereq:KC)
          OPTIONAL MATCH (target)-[m:MASTERS]->(prereq)
          WHERE COALESCE(m.probability_mastery, 0.0) < 0.5
      }
    RETURN q.question_id AS q, k.kc_id AS kc, COUNT(DISTINCT neighbor) AS score
    ORDER BY score DESC
    LIMIT 1
    """
    cypher_fallback = """
    MATCH (s:Student {student_id: $student_id}), (q:Question)-[:TESTS]->(k:KC)
    WHERE NOT (s)-[:PERFORMED]->()-[:ON_QUESTION]->(q)
    RETURN q.question_id AS q, k.kc_id AS kc
    LIMIT 1
    """
    with driver.session() as session:
        rec = session.run(cypher_knn, student_id=target_student_id).single()
        if rec:
            print(f"  [RECOMENDAÇÃO KNN] Questão: {rec['q']} (KC: {rec['kc']})")
            return rec["q"], rec["kc"]

        fb = session.run(cypher_fallback, student_id=target_student_id).single()
        if fb:
            print(f"  [RECOMENDAÇÃO FALLBACK] Questão: {fb['q']} (KC: {fb['kc']})")
            return fb["q"], fb["kc"]

    return None, None


def listar_todos_prerequisitos(driver: Driver, student_id: str = "STUDENT_0") -> list:
    """Lista todos os conceitos praticados pelo aluno e o status pedagógico de seus pré-requisitos."""
    query = """
    MATCH (s:Student {student_id: $student_id})-[m_alvo:MASTERS]->(kc_alvo:KC)
    MATCH (kc_alvo)-[:REQUIRES]->(kc_pre:KC)
    OPTIONAL MATCH (s)-[m_pre:MASTERS]->(kc_pre)
    WITH kc_alvo.kc_id AS conceito_alvo,
         round(m_alvo.probability_mastery, 2) AS dom_alvo,
         kc_pre.kc_id AS pre_requisito,
         round(COALESCE(m_pre.probability_mastery, 0.0), 2) AS dom_pre
    RETURN DISTINCT conceito_alvo, dom_alvo, pre_requisito, dom_pre
    ORDER BY dom_pre ASC, conceito_alvo ASC
    """
    with driver.session() as session:
        resultados = session.run(query, student_id=student_id).data()

    print(f"\n=== MAPA COMPLETO DE PRÉ-REQUISITOS: {student_id} ===")
    if not resultados:
        print("Nenhum pré-requisito mapeado para os conceitos interagidos por este aluno.")
        return []

    for r in resultados:
        if r["dom_pre"] < 0.50:
            status = "BLOQUEADO (ZDP < 0.50)"
        elif r["dom_pre"] < 0.60:
            status = "ATENÇÃO (Lacuna < 0.60)"
        else:
            status = "DOMINADO (Liberado)"

        print(
            f"Conceito: {r['conceito_alvo']} (Dom: {r['dom_alvo']}) "
            f"--> Exige: {r['pre_requisito']} (Dom: {r['dom_pre']}) | [{status}]"
        )
    return resultados


# =========================================================================
# 7. VALIDAÇÃO MÉTRICA E VISUALIZAÇÃO CIENTÍFICA
# =========================================================================
def demonstrar_e_validar_resultados(df_merged: pd.DataFrame, X_combined: np.ndarray) -> None:
    """Calcula o Silhouette Score, gera a projeção t-SNE 2D, exibe e exporta os perfis."""
    score = silhouette_score(X_combined, df_merged["cluster"])
    print(f"\n>>> Silhouette Score do Agrupamento: {score:.4f}")

    X_2d = TSNE(n_components=2, random_state=42, perplexity=15).fit_transform(X_combined)
    plt.figure(figsize=(8, 5))

    cores = {
        "Perfil_Alto_Desempenho": "#2ecc71",
        "Perfil_Medio_Desempenho": "#f1c40f",
        "Perfil_Em_Risco": "#e74c3c",
    }
    for perfil, cor in cores.items():
        sub = X_2d[df_merged["nome_cluster"] == perfil]
        if len(sub) > 0:
            plt.scatter(sub[:, 0], sub[:, 1], c=cor, label=perfil, alpha=0.85, edgecolors="k", s=80)

    plt.title("Espaço Vetorial Node2Vec + K-Means (t-SNE 2D)")
    plt.xlabel("Componente t-SNE 1")
    plt.ylabel("Componente t-SNE 2")
    plt.legend(loc="best")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    caminho_img = os.path.join(BASE_DIR, "demonstracao_node2vec_grafo.png")
    plt.savefig(caminho_img, dpi=300)
    print(f">>> Figura t-SNE salva com sucesso em: {caminho_img}")
    plt.show()

    caminho_csv = os.path.join(BASE_DIR, "perfis_cognitivos_atualizados.csv")
    df_merged.to_csv(caminho_csv, index=False)
    print(f">>> Perfis Cognitivos salvos em: {caminho_csv}")
    print(df_merged[["student_id", "perfil_cognitivo", "taxa_acerto", "media_dominio"]].head(10))


def plotar_grafo_embeddings(G: nx.Graph, filepath: str) -> None:
    """Visualiza a rede bipartida completa (Estudantes vs Conceitos) usada pelo Node2Vec."""
    plt.figure(figsize=(12, 9))
    pos = nx.spring_layout(G, k=0.25, iterations=40, seed=42)

    students = [n for n in G.nodes() if str(n).startswith("STUDENT_")]
    kcs = [n for n in G.nodes() if not str(n).startswith("STUDENT_")]

    arestas_acerto = [(u, v) for u, v, d in G.edges(data=True) if d.get("weight") == 1.0]
    arestas_erro = [(u, v) for u, v, d in G.edges(data=True) if d.get("weight") < 1.0]

    nx.draw_networkx_edges(
        G, pos, edgelist=arestas_acerto, edge_color="#2ecc71", alpha=0.25, width=0.8
    )
    nx.draw_networkx_edges(
        G, pos, edgelist=arestas_erro, edge_color="#e74c3c", alpha=0.25, width=0.8
    )

    nx.draw_networkx_nodes(
        G, pos, nodelist=kcs, node_color="#f39c12", node_size=35, alpha=0.75, label="Conceitos (KCs)"
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=students,
        node_color="#2980b9",
        node_size=140,
        edgecolors="white",
        linewidths=0.8,
        label=f"Estudantes ({len(students)})",
    )

    labels_estudantes = {n: n.replace("STUDENT_", "S") for n in students}
    nx.draw_networkx_labels(
        G, pos, labels=labels_estudantes, font_size=6, font_color="black", font_weight="bold"
    )

    plt.title(
        f"Topologia Completa para Passeios Aleatórios Node2Vec "
        f"({G.number_of_nodes()} nós, {G.number_of_edges()} arestas)",
        fontsize=12,
        fontweight="bold",
    )
    plt.legend(scatterpoints=1, loc="upper right", frameon=True)
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    print(f">>> Grafo topológico dos embeddings salvo em: {filepath}")
    plt.show()


def extrair_grafo_prerequisitos_aluno(driver: Driver, student_id: str = "STUDENT_0") -> nx.DiGraph:
    """Extrai o grafo direcionado de conceitos praticados e seus pré-requisitos para um aluno."""
    query = """
    MATCH (s:Student {student_id: $student_id})-[m_alvo:MASTERS]->(kc_alvo:KC)
    MATCH (kc_alvo)-[:REQUIRES]->(kc_pre:KC)
    OPTIONAL MATCH (s)-[m_pre:MASTERS]->(kc_pre)
    RETURN DISTINCT kc_alvo.kc_id AS conceito_alvo,
           round(m_alvo.probability_mastery, 2) AS dom_alvo,
           kc_pre.kc_id AS pre_requisito,
           round(COALESCE(m_pre.probability_mastery, 0.0), 2) AS dom_pre
    LIMIT 35
    """
    G = nx.DiGraph()
    G.add_node(student_id, tipo="Student", dominio=1.0)

    with driver.session() as session:
        resultados = session.run(query, student_id=student_id).data()

    for r in resultados:
        c_alvo = r["conceito_alvo"]
        d_alvo = r["dom_alvo"]
        c_pre = r["pre_requisito"]
        d_pre = r["dom_pre"]

        if c_alvo not in G:
            G.add_node(c_alvo, tipo="KC", dominio=d_alvo)

        if d_pre < 0.50:
            status = "Bloqueado"
        elif d_pre < 0.60:
            status = "Atencao"
        else:
            status = "Dominado"

        if c_pre not in G:
            G.add_node(c_pre, tipo=status, dominio=d_pre)

        G.add_edge(student_id, c_alvo, label=f"Dom: {d_alvo:.2f}", tipo="MASTERS")
        G.add_edge(c_alvo, c_pre, label="REQUIRES", tipo="REQUIRES")

    return G


def plotar_mapa_prerequisitos_aluno(
    G: nx.DiGraph, filepath: str, student_id: str = "STUDENT_0"
) -> None:
    """Renderiza e salva em 300 DPI o mapa de pré-requisitos e trava pedagógica ZDP do estudante."""
    if G.number_of_nodes() <= 1:
        print(f">>> Nenhum pré-requisito encontrado para plotar o grafo de {student_id}.")
        return

    plt.figure(figsize=(14, 9))
    pos = nx.spring_layout(G, k=1.2, iterations=60, seed=42)

    no_aluno = [n for n, d in G.nodes(data=True) if d.get("tipo") == "Student"]
    nos_alvo = [n for n, d in G.nodes(data=True) if d.get("tipo") == "KC"]
    nos_dominados = [n for n, d in G.nodes(data=True) if d.get("tipo") == "Dominado"]
    nos_atencao = [n for n, d in G.nodes(data=True) if d.get("tipo") == "Atencao"]
    nos_bloqueados = [n for n, d in G.nodes(data=True) if d.get("tipo") == "Bloqueado"]

    nx.draw_networkx_nodes(
        G, pos, nodelist=no_aluno, node_color="#2980b9", node_size=2100,
        edgecolors="black", linewidths=1.5, label=f"Estudante ({student_id})"
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=nos_alvo, node_color="#8e44ad", node_size=1450,
        edgecolors="black", linewidths=1.0, label="Conceito Praticado"
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=nos_dominados, node_color="#27ae60", node_size=1400,
        edgecolors="black", linewidths=1.0, label="Pré-req Dominado (>= 0.60)"
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=nos_atencao, node_color="#f39c12", node_size=1400,
        edgecolors="black", linewidths=1.0, label="Pré-req Atenção (0.50 - 0.59)"
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=nos_bloqueados, node_color="#e74c3c", node_size=1400,
        edgecolors="black", linewidths=1.2, label="Pré-req Bloqueado ZDP (< 0.50)"
    )

    arestas_masters = [(u, v) for u, v, d in G.edges(data=True) if d.get("tipo") == "MASTERS"]
    arestas_requires = [(u, v) for u, v, d in G.edges(data=True) if d.get("tipo") == "REQUIRES"]

    nx.draw_networkx_edges(
        G, pos, edgelist=arestas_masters, arrowstyle="->", arrowsize=16,
        edge_color="#34495e", style="dashed", width=1.4
    )
    nx.draw_networkx_edges(
        G, pos, edgelist=arestas_requires, arrowstyle="->", arrowsize=18,
        edge_color="#c0392b", style="solid", width=2.0
    )

    labels_nos = {
        n: n if d.get("tipo") == "Student" else f"{n}\n(Dom: {d.get('dominio', 0.0):.2f})"
        for n, d in G.nodes(data=True)
    }
    nx.draw_networkx_labels(
        G, pos, labels=labels_nos, font_size=7.5, font_weight="bold", font_color="white"
    )

    edge_labels = nx.get_edge_attributes(G, "label")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, font_color="#2c3e50")

    plt.title(
        f"Mapa de Pré-Requisitos e Trava Pedagógica (ZDP) — {student_id}",
        fontsize=13,
        fontweight="bold",
    )
    plt.legend(scatterpoints=1, loc="upper left", frameon=True, fontsize=9)
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    print(f">>> Grafo de pré-requisitos do aluno salvo em: {filepath}")
    plt.show()


def extrair_subgrafo_neo4j(driver: Driver, student_id: str = "STUDENT_0") -> nx.DiGraph:
    """Extrai o subgrafo direcionado de interações e dependências de um estudante."""
    cypher_query = """
    MATCH (s:Student {student_id: $student_id})-[:PERFORMED]->(i:Interaction)-[:ON_QUESTION]->(q:Question)-[:TESTS]->(k:KC)
    OPTIONAL MATCH (k)-[:REQUIRES]->(prereq:KC)
    RETURN s.student_id AS student,
           q.question_id AS question,
           k.kc_id AS concept,
           prereq.kc_id AS prereq_concept,
           i.correct AS correct
    LIMIT 25
    """
    G = nx.DiGraph()

    with driver.session() as session:
        for row in session.run(cypher_query, student_id=student_id):
            st = row["student"]
            q = row["question"]
            kc = row["concept"]
            prereq = row["prereq_concept"]
            acerto = "Acerto" if row["correct"] == 1 else "Erro"

            G.add_node(st, type="Student")
            G.add_node(q, type="Question")
            G.add_node(kc, type="KC")

            G.add_edge(st, q, label=acerto)
            G.add_edge(q, kc, label="TESTS")

            if prereq:
                G.add_node(prereq, type="KC")
                G.add_edge(kc, prereq, label="REQUIRES")

    return G


def plotar_grafo_conhecimento(G: nx.DiGraph, filepath: str) -> None:
    """Renderiza e salva o subgrafo de conhecimento em alta resolução (300 DPI)."""
    plt.figure(figsize=(11, 7))
    pos = nx.spring_layout(G, k=0.8, seed=42)

    students = [n for n, d in G.nodes(data=True) if d.get("type") == "Student"]
    questions = [n for n, d in G.nodes(data=True) if d.get("type") == "Question"]
    kcs = [n for n, d in G.nodes(data=True) if d.get("type") == "KC"]

    nx.draw_networkx_nodes(
        G, pos, nodelist=students, node_color="#3498db", node_size=1200, label="Estudante"
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=questions, node_color="#9b59b6", node_size=900, label="Questão"
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=kcs, node_color="#2ecc71", node_size=1000, label="Conceito (KC)"
    )

    nx.draw_networkx_edges(
        G, pos, arrowstyle="->", arrowsize=15, edge_color="#7f8c8d", width=1.5
    )
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight="bold", font_color="white")

    edge_labels = nx.get_edge_attributes(G, "label")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, alpha=0.8)

    plt.title(
        "Representação do Subgrafo de Conhecimento e Interações no Neo4j",
        fontsize=12,
        fontweight="bold",
    )
    plt.legend(scatterpoints=1, loc="lower right", frameon=True)
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    print(f">>> Figura do grafo salva com sucesso em: {filepath}")
    plt.show()


# =========================================================================
# 8. PIPELINE DE EXECUÇÃO PRINCIPAL
# =========================================================================
def main() -> None:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    aluno_alvo = "STUDENT_0"

    try:
        # 1. Carga, estruturação do grafo e inferência de pré-requisitos
        df = carregar_dados()
        processar_e_ingerir_dados(driver, df, max_alunos=MAX_ALUNOS)
        inferir_mapa_pre_requisitos(driver)

        # 2. Listagem e visualização do mapa individual de pré-requisitos (ZDP)
        listar_todos_prerequisitos(driver, student_id=aluno_alvo)
        grafo_prereq = extrair_grafo_prerequisitos_aluno(driver, student_id=aluno_alvo)
        caminho_prereq = os.path.join(BASE_DIR, "mapa_prerequisitos_aluno.png")
        plotar_mapa_prerequisitos_aluno(grafo_prereq, caminho_prereq, student_id=aluno_alvo)

        # 3. Clusterização cognitiva
        df_final, X_comp = atualizar_perfis_node2vec_kmeans(
            driver, n_clusters=3, limit=MAX_ALUNOS
        )

        # 4. Simulação de interação e diagnóstico
        registrar_resposta_aluno(driver, aluno_alvo, "Q_1", correct=0, response_time_ms=12000)
        diagnosticar_falha(driver, aluno_alvo, "KC_1")

        # 5. Recomendação adaptativa KNN + ZDP
        prox_q, _ = recomendar_proxima_questao_knn(driver, aluno_alvo)
        if prox_q:
            registrar_resposta_aluno(driver, aluno_alvo, prox_q, correct=1, response_time_ms=6500)

        # 6. Validação métrica e geração da projeção t-SNE
        demonstrar_e_validar_resultados(df_final, X_comp)

        # 7. Visualização do Grafo Completo usado pelos Embeddings
        grafo_geral = construir_grafo_networkx(driver, limit=MAX_ALUNOS)
        print(
            f"\n>>> Grafo construído com {grafo_geral.number_of_nodes()} nós e "
            f"{grafo_geral.number_of_edges()} arestas."
        )
        caminho_grafo_emb = os.path.join(BASE_DIR, "grafo_topologico_embeddings.png")
        plotar_grafo_embeddings(grafo_geral, caminho_grafo_emb)

        # 8. Visualização do Subgrafo Individual do Estudante
        subgrafo = extrair_subgrafo_neo4j(driver, student_id=aluno_alvo)
        if subgrafo.number_of_nodes() > 0:
            caminho_subgrafo = os.path.join(BASE_DIR, "grafo_conhecimento_sbc.png")
            plotar_grafo_conhecimento(subgrafo, caminho_subgrafo)
            print("\n>>> Pipeline de Aprendizagem Adaptativa concluído com sucesso.")
        else:
            print(f"Nenhum nó encontrado para o estudante '{aluno_alvo}'.")

    except Exception as exc:
        print(f"Erro na execução: {exc}")

    finally:
        driver.close()
        print(">>> Conexão com o Neo4j encerrada.")


if __name__ == "__main__":
    main()