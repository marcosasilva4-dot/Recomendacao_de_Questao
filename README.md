# Recomendacao_de_Questao

# 🎓 Recomendação Adaptativa de Questões

> **Modelo híbrido de Aprendizagem Adaptativa** que integra bancos de dados orientados a grafos (**Neo4j**), vetorização topológica bipartida (**Node2Vec**), perfilamento cognitivo (**K-Means Ponderado**) e filtragem colaborativa (**KNN**) acoplada a uma trava pedagógica explícita fundamentada na **Zona de Desenvolvimento Proximal (ZDP)** de Vygotsky.
>
> a base de dados utilizada foi https://github.com/ai4ed/XES3G5M/tree/main o csv que foi utilizado para o projeto foi train_valid_sequences.csv  e o test_window_sequences_quelevel.csv

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.x-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## 📌 Visão Geral

Plataformas educacionais tradicionais frequentemente operam com trilhas estáticas de exercícios, expondo estudantes a conteúdos avançados sem verificar o domínio de pré-requisitos essenciais. Isso gera lacunas conceituais acumulativas, frustração e evasão escolar.

Este repositório implementa o pipeline experimental desenvolvido no **Programa de Pós-Graduação em Informática Aplicada (PPGIA — UFRPE)**, estruturado em **5 etapas sequenciais**:

```text
[1. Base XES3G5M] ──▶ [2. Grafo Neo4j & [:REQUIRES]] ──▶ [3. Embeddings Node2Vec] ──▶ [4. Perfis K-Means] ──▶ [5. Recomendação KNN + Trava ZDP]
