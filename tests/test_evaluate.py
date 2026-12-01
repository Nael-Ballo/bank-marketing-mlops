import numpy as np
import pytest

from mlops_projet.models.evaluate import cout_metier, meilleur_seuil

# les 4 clients du contrôle de la partie 1 : le 1er et le 3e ont souscrit
Y = np.array([1, 0, 1, 0])
PROBA = np.array([0.9, 0.4, 0.2, 0.05])


@pytest.mark.parametrize(
    ("seuil", "attendu"),
    [
        (0.5, 55.0),  # 1 appel (5 €) + 1 souscripteur manqué (50 €)
        (0.3, 60.0),  # 2 appels (10 €) + 1 manqué (50 €)
        (0.1, 15.0),  # 3 appels (15 €), aucun manqué
        (0.0, 20.0),  # tout le monde appelé : 4 × 5 €
        # proba == seuil : >= appelle le 1er client (5 €) + 3e manqué (50 €) ;
        # avec > on n'appellerait personne (2 manqués = 100 €)
        (0.9, 55.0),
    ],
)
def test_cout_par_seuil(seuil, attendu):
    assert cout_metier(Y, PROBA, seuil) == attendu


def test_seuil_hors_de_0_1():
    with pytest.raises(ValueError):
        cout_metier(Y, PROBA, 1.5)


def test_meilleur_seuil():
    assert meilleur_seuil(Y, PROBA, [0.5, 0.3, 0.1]) == (0.1, 15.0)
