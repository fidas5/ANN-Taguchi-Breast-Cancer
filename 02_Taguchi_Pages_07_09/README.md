# 2 · Méthode de Taguchi et choix du nombre de neurones

**Pages 7 à 9** · [Article, page 7](<../peerj-cs-07-344 (2).pdf#page=7>) · [Notebook](../WDBC_ANN_Taguchi.ipynb) · [Répartition des données](../01_WDBC_Pages_05_06/README.md)

**Pourquoi les auteurs retiennent-ils 15 neurones ?** À la page 8, cherche la troisième répartition, 70/15/15. Lis la colonne *Validation accuracy* pour 14, 15 et 16 neurones. Tu trouveras 97,5 %, **98,3 %** et 98,2 %. Le réseau à 15 neurones gagne de 0,1 point sur celui à 16. Il reste à vérifier les autres répartitions et à voir si Python retrouve ce résultat.

| Étape | Cellule du notebook | Repère à chercher avec Ctrl + F |
| --- | --- | --- |
| Décoder le tableau 1 et préparer les essais | 11 | `facteurs =` |
| Entraîner les réseaux du tableau 2 | 12 | `def diviser` |
| Comparer les maxima de validation | 14 | `def maxima` |

Les positions comptent les blocs de texte depuis le titre. Les numéros entre crochets dépendent de l’ordre d’exécution. Pour refaire les calculs, exécute les cellules depuis le début jusqu’à la cellule 14 avec **Maj + Entrée**. Les extraits expliquent le code déjà présent. Les vérifications de la dernière section sont facultatives.

## 1. Page 7 · Comment lire le tableau 1 ?

Un plan d’expériences organise les réglages à tester. Dans un plan orthogonal à deux niveaux, les combinaisons de niveaux de deux colonnes apparaissent de façon équilibrée. L’article présente deux outils de Taguchi, la matrice des essais (*Orthogonal Array*, OA) et le rapport signal sur bruit. Les auteurs utilisent la matrice et comparent les exactitudes de validation. Ils ne publient aucun calcul du rapport signal sur bruit pour ces essais.

Dans la notation $L_M(2^N)$, $M$ compte les lignes, $N$ les colonnes et 2 les niveaux possibles, ici 0 et 1. Le tableau 1 comporte 21 lignes et 20 colonnes, de F1 à F20. Chaque ligne imprimée présente un seul 1. Le notebook interprète sa **position** comme la taille de la couche cachée.

### Cellule 11 · Reconstituer les lignes

```python
facteurs = np.array([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,19])
OA = np.eye(20, dtype=int)[facteurs-1]
assert OA.shape == (21, 20) and np.all(OA.sum(axis=1) == 1)
```

1. `facteurs` transcrit les positions des 1 dans le tableau. La dernière ligne active de nouveau F19.
2. `np.eye(20)` crée 20 lignes avec un 1 sur la diagonale. Python numérote à partir de 0. Pour F15, `facteurs-1` donne donc l’indice 14.
3. `OA.sum(axis=1)` additionne les valeurs de chaque ligne. Le contrôle vérifie les dimensions et la présence d’un seul 1 par ligne. Il ne vérifie pas l’orthogonalité.

```python
actifs = OA @ np.arange(1, 21)
tailles = list(dict.fromkeys(int(h) for h in actifs if 10 <= h <= 20))
```

Imagine une ligne réduite à quatre colonnes. Avec `[0, 0, 1, 0]`, le produit par `[1, 2, 3, 4]` donne $0×1+0×2+1×3+0×4=3$. La même opération sur la ligne 15 donne 15. Additionner les 1 donnerait toujours 1.

Le filtre garde les tailles 10 à 20 que les auteurs évaluent au tableau 2. `dict.fromkeys` conserve la première occurrence de chaque taille. F19 apparaît donc une seule fois dans la liste finale.

> **Pourquoi 21 lignes, puis 44 entraînements ?** La page 9 évoque $2^{20}=1\,048\,576$ combinaisons pour 20 facteurs binaires indépendants. Dans le tableau imprimé, F1 et F2 ne valent jamais 1 simultanément. Les quatre combinaisons de ces deux colonnes ne sont donc pas équilibrées. En outre, la formule $M=2^K$ de la page 7 ne donne pas 21 pour un entier $K$. Le notebook reproduit la matrice telle qu’elle apparaît puis parcourt toutes les configurations du tableau 2. L’article ne fournit pas de dérivation orthogonale reliant ces deux tableaux.

## 2. Pages 8 et 9 · Construire les 44 configurations

### Cellule 11 · Croiser les tailles et les répartitions

```python
L4 = np.array([[50,25,25], [60,20,20], [70,15,15], [80,10,10]])
assert np.all(L4.sum(axis=1) == 100)
partitions = {'/'.join(map(str, ligne)): tuple(ligne) for ligne in L4}
essais = [(nom, h) for j, nom in enumerate(partitions) for h in tailles[::(-1)**j]]
assert len(essais) == len(set(essais)) == 44
```

Chaque ligne contient les pourcentages d’apprentissage, de validation et de test. Le nom `L4` reprend celui de l’article. Le code lit directement les quatre répartitions publiées. Il ne génère pas de matrice binaire supplémentaire.

| Page | Répartition | Ordre des tailles | Nombre d’essais |
| --- | --- | --- | ---: |
| 8 | 50/25/25 | 10 à 20 | 11 |
| 8 | 60/20/20 | 20 à 10 | 11 |
| 8 | 70/15/15 | 10 à 20 | 11 |
| 9 | 80/10/10 | 20 à 10 | 11 |

`partitions` associe le texte `'70/15/15'` au triplet `(70, 15, 15)`. Avec `enumerate`, le compteur `j` vaut 0, 1, 2 puis 3. Le pas `(-1)**j` vaut successivement 1, −1, 1 et −1. Cela reproduit l’ordre de lecture de l’article. `set(essais)` enlève les doublons pour vérifier que les **4 × 11 = 44 couples** sont distincts.

## 3. Cellule 12 · Suivre un entraînement de bout en bout

```python
rng = np.random.default_rng(SEED)
A = preparer(tous)
resultats = []
for nom, ratios in partitions.items():
    groupes = diviser(tous, ratios, rng)
    for partition, h in essais:
        if partition != nom:
            continue
        P, _, _ = entrainer(A, groupes, h, rng)
        resultats.append([nom, h, *[exactitude(P, i) for i in groupes[:2]]])
```

Suis le couple `('70/15/15', 15)`.

1. `preparer(tous)` normalise les 569 observations avant la division. Les bornes de normalisation dépendent donc aussi de la validation et du test internes. C’est une limite de cette comparaison.
2. `diviser` mélange les indices et attribue 399 cas à l’apprentissage, 85 à la validation et 85 au test. L’appel se trouve avant la boucle intérieure. Les onze réseaux de cette répartition reçoivent donc les mêmes groupes.
3. `continue` saute les couples des trois autres répartitions. Pour notre couple, `h` vaut 15. La fonction `entrainer` ajuste un nouveau réseau. La graine fixe la suite des tirages, mais les réseaux ont des poids initiaux différents.
4. `P` contient les deux probabilités prédites pour chaque cas. Les deux `_` indiquent que l’historique et les poids renvoyés ne sont pas utilisés dans cette boucle.
5. `groupes[:2]` conserve l’apprentissage et la validation. Le symbole `*` place leurs deux scores dans deux colonnes séparées. Le score de test ne sert pas à sélectionner la taille.

La fonction `exactitude` se trouve dans la cellule 7.

```python
def exactitude(P, i):
    return 100 * np.mean(P[i].argmax(1) == y[i])
```

`argmax(1)` choisit la classe de probabilité maximale pour chaque observation. La comparaison avec `y[i]` donne vrai ou faux. La moyenne de ces réponses donne la proportion correcte. Sur les 85 cas de validation, **83 bonnes réponses sur 85 donnent 97,65 %**. Une erreur supplémentaire ferait tomber le score à 96,47 %.

## 4. Cellule 12 · Séparer les mesures et les références

```python
plan = pd.DataFrame(resultats, columns=['Partition', 'Neurones', 'Appr. (%)', 'Val. (%)'])
```

Le tableau `plan` contient déjà les résultats des entraînements à ce stade. Le tableau `ref2` est ensuite saisi à partir des pages 8 et 9.

```python
assert np.array_equal(plan.Neurones, ref2[:, 0])
plan[['Appr. article', 'Val. article']] = ref2[:, 1:]
plan['Écart val.'] = plan['Val. (%)'] - plan['Val. article']
```

| 70/15/15 avec 15 neurones | Apprentissage | Validation |
| --- | ---: | ---: |
| Article, page 8 | 98,50 % | 98,30 % |
| Exécution enregistrée | 96,99 % | 97,65 % |

L’écart de validation vaut **−0,65 point**. Avec 85 observations, 83 réponses correctes donnent 97,65 % et 84 donnent 98,82 %. Il est impossible d’obtenir 98,3 % avec un seul comptage sur ces 85 cas. Les auteurs ne détaillent pas suffisamment les répétitions et les arrondis pour expliquer ce chiffre.

## 5. Cellule 14 · Quel réglage gagne ?

```python
def maxima(table, colonne):
    return table.loc[table[colonne].eq(table[colonne].max())].copy()

optimum_local = maxima(plan, 'Val. (%)')
optimum_article = maxima(plan, 'Val. article')
```

`.max()` trouve le score le plus élevé. `.eq(...)` marque toutes les lignes qui l’atteignent. `.loc[...]` conserve ces lignes, y compris les ex æquo. Voici les maxima par répartition.

| Répartition | Meilleures tailles publiées | Validation publiée | Meilleures tailles Python | Validation Python |
| --- | --- | ---: | --- | ---: |
| 50/25/25 | 15 | 93,90 % | 10, 11, 13, 17, 19 | 95,07 % |
| 60/20/20 | 14, 15 | 96,20 % | 12, 15, 16, 17, 18, 19 | **98,25 %** |
| 70/15/15 | 15 | **98,30 %** | 10, 11, 13, 14, 15, 16, 17, 18, 20 | 97,65 % |
| 80/10/10 | 13, 15 | 93,80 % | 14, 20 | **98,25 %** |

Le tableau publié donne un maximum global unique. Dans le notebook, huit configurations partagent le maximum global. Pour 70/15/15, neuf tailles atteignent le même score. Cela ne signifie pas que les neuf réseaux se trompent sur les mêmes observations.

```python
choix = optimum_article.iloc[0]
h_article = int(choix['Neurones'])
ratio_article = partitions[choix['Partition']]
```

La suite utilise **15 neurones et 70/15/15** pour évaluer le modèle décrit par les auteurs. Le code prend ces paramètres dans `optimum_article`. Si l’objectif était de choisir uniquement à partir de nos résultats, il faudrait examiner les huit lignes de `optimum_local`.

## 6. Vérifier les résultats en trois commandes

Après la cellule 14, ces commandes peuvent être exécutées dans une cellule temporaire. Elles consultent les résultats existants sans relancer l’apprentissage.

```python
print(len(essais), len(optimum_local))
display(plan.loc[(plan['Partition'] == '70/15/15') & (plan['Neurones'] == 15)].round(2))
display(optimum_local[['Partition', 'Neurones', 'Val. (%)']].round(2))
```

La première ligne doit afficher `44 8` avec les tirages enregistrés. La deuxième isole la ligne étudiée. La troisième montre les six maxima en 60/20/20 et les deux en 80/10/10.

> **Conclusion.** Le tableau 1 décrit le codage des facteurs. Le tableau 2 permet de comparer 11 tailles sur quatre répartitions. Les 98,3 % de la page 8 sont un score de validation servant au choix du réseau. Les 98,8 % du résumé correspondent à la moyenne de test des 30 simulations présentées plus loin.
