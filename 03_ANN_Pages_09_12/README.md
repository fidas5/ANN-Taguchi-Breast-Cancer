# 3 · Du prélèvement à la prédiction avec un réseau de neurones

**Pages 9 à 12** · [Article, page 9](<../peerj-cs-07-344 (2).pdf#page=9>) · [Notebook](../WDBC_ANN_Taguchi.ipynb) · [Méthode de Taguchi](../02_Taguchi_Pages_07_09/README.md)

**Comment le réseau passe-t-il de 30 mesures à une décision ?** Le TP 2 a expliqué pourquoi les auteurs ont retenu 15 neurones. Ici, on ouvre la fonction `entrainer` appelée pendant chaque essai. On suivra le premier cas du test externe de la première simulation, puis on vérifiera sa prédiction avec les poids appris.

![Réseau de la cellule 18 avec 30 entrées, 15 neurones cachés et deux sorties](architecture-ann.png)

*Figure produite par le notebook. Pour lire les deux colonnes de probabilités dans le bon ordre, utilise la liste `classes = ['Bénigne', 'Maligne']`.*

| Page | Question | Cellule et repère à chercher avec Ctrl + F |
| --- | --- | --- |
| 9 | Que calcule un neurone ? | 7 · `def initialiser` et `def reseau` |
| 10 | Comment apprend-il ? | 7 · `def entropie` et 9 · `def entrainer` |
| 11 | Comment mesurer la réussite ? | 7 · `def exactitude` |
| 12 | Comment lire les figures 3 et 4 ? | 16 · `poids_exemple` et 18 · `couches =` |

Les positions comptent tous les blocs depuis le titre. Les numéros entre crochets changent quand on réexécute une cellule. Pour essayer les calculs, exécute le notebook dans l’ordre jusqu’à la cellule 18 avec **Maj + Entrée**. Les extraits des fonctions se lisent dans leur contexte. Seuls les deux blocs de la section 7 sont à exécuter séparément.

## 1. Page 9 · Que fait un neurone ?

Une ligne de WDBC fournit 30 valeurs. Chaque neurone caché reçoit ces mêmes 30 valeurs et possède ses propres poids. Un **poids** multiplie une entrée. Un **biais** est une valeur ajoutée à la somme. La **fonction d’activation** transforme cette somme pour permettre au réseau d’apprendre des relations non linéaires.

Prenons deux entrées pour pouvoir calculer à la main. Ce petit exemple illustre le mécanisme.

| Entrée | Valeur | Poids | Produit |
| --- | ---: | ---: | ---: |
| Rayon normalisé | 0,6 | 0,5 | 0,30 |
| Texture normalisée | −0,2 | 0,4 | −0,08 |

Avec un biais de 0,10, on obtient $z=0{,}30-0{,}08+0{,}10=0{,}32$. La sortie du neurone vaut $\tanh(0{,}32)\approx0{,}310$. Cette valeur est un signal intermédiaire. Les probabilités viendront à la sortie du réseau.

### Cellule 7 · D’où viennent les poids ?

```python
def initialiser(d, h, rng):
    W = rng.uniform(-1, 1, (d, h))
    beta = 0.7 * h**(1/d)
    W *= beta / np.linalg.norm(W, axis=0)
    b = beta * np.linspace(-1, 1, h) * np.sign(W[0])
    return np.r_[W.ravel(), b, rng.uniform(-1, 1, 2*h), np.zeros(2)]
```

1. `d` vaut 30 et `h` vaut 15 pour le modèle publié. Le générateur `rng` fournit des poids de départ différents pour chaque neurone.
2. `beta` fixe la longueur initiale de chaque colonne de `W`. Avec `axis=0`, on travaille colonne par colonne. Une colonne contient les 30 poids d’un neurone.
3. `np.linspace` répartit les biais cachés sur un intervalle. Les deux biais de sortie commencent à zéro.
4. `ravel()` met la matrice à plat. `np.r_` assemble tous les paramètres dans un seul vecteur `w` que l’optimiseur pourra modifier.

Cette initialisation de type Nguyen–Widrow est un choix de traduction Python. Le supplément MATLAB S1 ne donne pas les poids de départ des auteurs.

| Symbole | Rôle | Dimensions | Paramètres |
| --- | --- | --- | ---: |
| `W` | Entrées vers couche cachée | 30 × 15 | 450 |
| `b` | Biais cachés | 15 | 15 |
| `V` | Couche cachée vers sorties | 15 × 2 | 30 |
| `c` | Biais de sortie | 2 | 2 |
| **Total** | Vecteur `w` | | **497** |

**La distinction essentielle.** Le nombre de neurones est un hyperparamètre choisi pendant les essais du TP 2. Une fois cette taille fixée, l’apprentissage ajuste les 497 poids et biais.

## 2. Page 10 · Propagation avant

Un réseau *feed-forward* calcule successivement les sorties de chaque couche, de l’entrée vers le diagnostic. Le texte appelle le modèle retenu IANN (*Improved Artificial Neural Network*). La méthode de Taguchi intervient dans le choix de sa configuration.

### Cellule 7 · Lire le vecteur des paramètres

```python
def reseau(w, A, h, cible=None):
    k = A.shape[1] * h
    W, b = w[:k].reshape(-1, h), w[k:k+h]
    V, c = w[k+h:-2].reshape(h, 2), w[-2:]
```

Pour le réseau publié, `k = 30 × 15 = 450`. La fonction replace les 450 premiers nombres dans une matrice de 15 colonnes. Le `-1` de `reshape` laisse NumPy retrouver les 30 lignes. Les 15 valeurs suivantes forment `b`, les 30 suivantes forment `V` et les deux dernières forment `c`.

### Calculer les 15 activations, puis les deux scores

```python
H = np.tanh(A @ W + b)
logits = H @ V + c
```

Le symbole `@` représente le produit matriciel. Pour une observation, on peut suivre les dimensions sur chaque ligne.

| Opération | Dimensions du produit | Résultat |
| --- | --- | --- |
| `A @ W` | (1 × 30) × (30 × 15) | 15 sommes pondérées |
| `np.tanh(... + b)` | 1 × 15 | 15 activations entre −1 et 1 |
| `H @ V + c` | (1 × 15) × (15 × 2), puis ajout de `c` | 2 scores bruts |

La page 10 emploie le terme général « sigmoïde ». Le notebook utilise la sigmoïde symétrique `tanh` pour traduire la couche cachée de `patternnet`. Une activation négative est donc normale.

### Transformer les scores en probabilités avec Softmax

```python
P = np.exp(logits - logits.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
if cible is None:
    return P
```

Pour la première observation du test externe, on retrouve les valeurs suivantes à l’arrondi près.

| Étape | Bénigne, colonne 0 | Maligne, colonne 1 |
| --- | ---: | ---: |
| Scores bruts | 1,4531 | −3,7594 |
| Après soustraction du maximum | 0 | −5,2125 |
| Après exponentielle | 1 | 0,00545 |
| Après division par la somme | **0,9946** | **0,0054** |

Soustraire le maximum évite des exponentielles trop grandes sans changer les probabilités. `axis=1` travaille sur les deux classes de chaque ligne. `keepdims=True` conserve une colonne pour effectuer la division. La première colonne est la plus grande. Le réseau prédit **bénigne**. Il n’a pas besoin du diagnostic réel pour faire cette prédiction.

## 3. Page 10 · Comment le réseau apprend-il de ses erreurs ?

### Cellules 5 et 7 · Cible et entropie croisée

```python
T = np.eye(2)[y]
```

La cible vaut `[1, 0]` pour une tumeur bénigne et `[0, 1]` pour une tumeur maligne. Le 1 désigne la bonne réponse.

```python
def entropie(cible, P):
    return -(cible * np.log(P.clip(1e-300))).sum() / len(P)
```

Pour une seule observation, cette formule revient à calculer $-\ln(p)$ avec la probabilité attribuée à la bonne classe. `clip` évite de prendre le logarithme de zéro.

| Probabilité donnée à la bonne classe | Perte approximative |
| ---: | ---: |
| 0,99 | 0,010 |
| 0,60 | 0,511 |
| 0,01 | 4,605 |

Les deux premières prédictions sont correctes en classification binaire. Leur perte diffère pourtant. L’entropie croisée permet donc à l’optimiseur de progresser même quand le nombre de bonnes réponses reste identique.

### Cellule 7 · Rétropropagation

```python
D = (P - cible) / len(A)
G = (D @ V.T) * (1 - H**2)
grad = np.r_[(A.T @ G).ravel(), G.sum(0), (H.T @ D).ravel(), D.sum(0)]
return entropie(cible, P), grad
```

1. `D` mesure la variation de la perte par rapport aux deux scores de sortie. Pour une seule observation bénigne avec `P = [0.8, 0.2]`, on trouve `[-0.2, 0.2]`.
2. `V.T` est la transposée de la matrice des poids de sortie. Elle permet de remonter des deux sorties vers les 15 neurones cachés. `1 - H**2` est la dérivée de la tangente hyperbolique.
3. `grad` rassemble les dérivées dans le même ordre que `w`, soit `W, b, V, c`. Il contient donc 497 valeurs pour le modèle publié.

La rétropropagation calcule le gradient. La fonction suivante utilise ce gradient pour proposer de nouveaux poids.

## 4. Cellule 9 · Entraînement et arrêt sur validation

Le texte de la page 10 décrit la descente de gradient de façon générale. Le [supplément S1](https://doi.org/10.7717/peerj-cs.344/supp-1) précise `trainscg`, le gradient conjugué à échelle adaptée. Le notebook en propose une traduction NumPy.

```python
train, val, test = groupes
B, C = A[train], T[train]
def objectif(w):
    return reseau(w, B, h, C)
```

Seules les lignes de `train` entrent dans le calcul du gradient. `B` contient les mesures et `C` les réponses attendues. Quand la cible est fournie, `reseau` renvoie la perte et le gradient.

```python
w = initialiser(A.shape[1], h, rng)
f, g = objectif(w)
direction = -g
```

Le réseau démarre avec ses poids initiaux. `f` mesure l’erreur et `g` indique comment elle varie. Le premier déplacement suit le gradient négatif.

```python
pas = -mu/delta
candidat = w + pas*direction
fn, gn = objectif(candidat)
ratio = 2*(fn - f)/(pas*mu)
succes = ratio >= 0
```

- `mu` mesure la pente dans la direction choisie. `delta` tient compte de la courbure estimée et de l’amortissement.
- `candidat` contient les poids proposés. `fn` et `gn` permettent d’évaluer cette proposition.
- `ratio` compare la réduction observée à la réduction attendue. Le code accepte ou refuse le pas, puis adapte l’amortissement. Pour les pas suivants, il peut combiner le nouveau gradient et la direction précédente.

### Pourquoi conserver les poids d’une époque antérieure ?

```python
v = entropie(T[val], P[val])
if v < minimum:
    minimum, meilleur, attente = v, w.copy(), 0
else:
    attente += 1
```

À chaque amélioration de la perte de validation, le programme mémorise les poids et remet le compteur à zéro. Après six époques sans amélioration, il s’arrête. Il peut aussi s’arrêter si le gradient est suffisamment petit ou si le plafond d’époques est atteint. La perte de test interne est enregistrée pour le graphique.

```python
return reseau(meilleur, A, h), np.array(journal), meilleur
```

Dans la première simulation enregistrée, le minimum apparaît à l’époque **16**, puis l’arrêt à l’époque **22**. La prédiction étudiée utilise les poids de l’époque 16. Ces valeurs illustrent notre exécution.

> **Deux choix différents.** Pendant l’entraînement d’un réseau, on conserve les poids qui minimisent l’entropie de validation. Entre les architectures du TP 2, on compare les exactitudes de validation.

## 5. Page 11 · Calculer l’exactitude

La figure 2 utilise quatre entrées pour illustrer le principe. Dans le projet WDBC, le notebook passe les 30 mesures à la fonction `reseau`. Le nombre d’entrées vient de `A.shape[1]`.

La formule de la page 11 additionne les vrais positifs et les vrais négatifs puis divise par le nombre total d’observations.

$$
\mathrm{Accuracy}=100\times\frac{VP+VN}{VP+VN+FP+FN}
$$

### Cellule 7 · Compter les bonnes prédictions

```python
def exactitude(P, i):
    return 100 * np.mean(P[i].argmax(1) == y[i])
```

- `P[i]` sélectionne les observations à évaluer.
- `argmax(1)` choisit la classe dont la probabilité est la plus élevée sur chaque ligne.
- `== y[i]` compare les décisions aux vrais diagnostics. La moyenne compte les réponses correctes en donnant 1 à vrai et 0 à faux.

Sur les 170 observations externes de la première simulation, le réseau en classe correctement 164, soit **164 / 170 × 100 = 96,47 %**. Ce chiffre concerne une seule simulation. La moyenne des 30 simulations est étudiée ensuite.

## 6. Page 12 · Relier les figures 3 et 4 au programme

**Figure 3.** On compte trois groupes de neurones, mais seulement deux transformations avec poids et biais. Le réseau a une couche cachée de 15 neurones et une couche de sortie à deux neurones. La cellule 18 reprend les dimensions du réseau effectivement entraîné et vérifie les 497 paramètres.

```python
entrees = preparer(exemple[0]).shape[1]
sorties = T.shape[1]
assert poids_exemple.size == (entrees+1)*h_article + (h_article+1)*sorties
assert np.allclose(reseau(poids_exemple, preparer(exemple[0]), h_article), exemple[3])
```

Les deux `+1` comptent un biais par neurone de la couche suivante. Le dernier contrôle réutilise les poids enregistrés pour vérifier que le réseau reproduit les mêmes probabilités.

**Figure 4.** Lis le schéma de haut en bas en suivant les six phases décrites page 10.

| Phase | Code correspondant | Ce qu’on vérifie |
| --- | --- | --- |
| Collecte | Cellule 4 · `fetch_ucirepo(id=17)` | Le dataset est WDBC. |
| Prétraitement | Cellule 5 · `preparer` | Les colonnes constantes sont écartées et les autres sont mises à l’échelle. Aucun autre filtre n’est spécifié dans S1. |
| Chargement dans l’outil | Cellules 4 et 5 · `X`, `y`, `T` | Les tableaux NumPy jouent le rôle des entrées et cibles MATLAB. |
| Répartition | Cellules 12 et 16 · `diviser` | Les indices d’apprentissage, validation et test sont séparés. |
| Apprentissage et validation | Cellules 7 et 9 · `reseau`, `entrainer` | Les poids sont ajustés puis sélectionnés sur validation. |
| Choix de la configuration | Cellules 11, 12 et 14 · `essais`, `optimum_article` | Le TP 2 explique les 44 essais et la différence entre le maximum local et celui de l’article. |

**Application au test externe.** La cellule 16 réserve 170 cas et subdivise les 399 autres en 279, 60 et 60. Ces effectifs sont précisés page 14. Pour cet exemple, la normalisation est ajustée sur les 399 cas du bloc, avant sa division interne. Les 170 cas externes restent exclus du calcul des bornes et du gradient. Le code calcule leurs prédictions, puis utilise leurs diagnostics pour évaluer le résultat.

## 7. Refaire une prédiction et contrôler le résultat

Après la cellule 18, exécute les deux blocs suivants dans l’ordre dans une cellule temporaire. Le premier décompose la fonction `reseau` pour examiner chaque étape. Il utilise les paramètres de la première simulation, conservés dans `poids_exemple`. Le suffixe `3` évite de remplacer les variables du notebook.

### A. Retrouver les deux probabilités à partir des poids

```python
bloc3, externe3, groupes3, P3, hist3 = exemple
i3 = externe3[0]
x3 = preparer(bloc3)[[i3]]
w3 = poids_exemple
W3 = w3[:450].reshape(30, 15)
b3 = w3[450:465]
V3 = w3[465:495].reshape(15, 2)
c3 = w3[495:]
z3 = x3 @ W3 + b3
H3 = np.tanh(z3)
L3 = H3 @ V3 + c3
p3 = np.exp(L3 - L3.max(axis=1, keepdims=True))
p3 /= p3.sum(axis=1, keepdims=True)
assert np.allclose(p3[0], P3[i3])
print(i3, z3[0, 0], H3[0, 0])
print(L3.round(4), p3.round(4))
print(classes[p3.argmax()], classes[y[i3]])
```

`externe3[0]` désigne la première position du test externe. `[[i3]]` conserve une matrice de forme (1, 30). On ajuste la normalisation avec `bloc3`, exactement comme pendant l’entraînement. Les indices 450, 465 et 495 sont les sommes cumulées des tailles de `W`, `b` et `V`. Ils correspondent uniquement au réseau 30 → 15 → 2.

| Point de contrôle | Résultat de référence arrondi |
| --- | --- |
| Indice de ligne Python dans WDBC | 247 |
| Première somme avec son biais | −0,06629 |
| Première activation cachée | −0,06620 |
| Scores des deux sorties | 1,4531 et −3,7594 |
| Probabilités | 0,9946 et 0,0054 |
| Classe prédite et classe réelle | Bénigne et bénigne |

Le contrôle essentiel est `np.allclose`. Il compare les deux probabilités recalculées à celles de la fonction du notebook avant arrondi. Une autre graine ou un autre ordre des données peut changer l’observation sélectionnée et les valeurs numériques.

### B. Retrouver les paramètres, les époques et le score

```python
print(w3.size, hist3[:, 1].argmin(), len(hist3)-1)
print(exactitude(P3, externe3))
print(np.sum(P3[externe3].argmax(1) == y[externe3]))
```

La première ligne affiche `497 16 22`. L’historique commence à l’époque 0, ce qui explique le `-1`. La deuxième donne environ 96,47 et la dernière 164.

**Vérification de compréhension.** Si le modèle renvoie `[0.40, 0.60]` pour une observation réellement maligne, quelle classe choisit-il et quelle perte obtient-il ?

<details>
<summary>Afficher la réponse</summary>

La classe 1, maligne, car 0,60 est supérieur à 0,40. La prédiction est correcte. Sa perte vaut $-\ln(0{,}60)\approx0{,}511$. Le réseau peut encore réduire cette perte en attribuant davantage de probabilité à la bonne classe.

</details>
