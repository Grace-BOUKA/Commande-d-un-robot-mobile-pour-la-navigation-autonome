# Projet de navigation autonome d'un robot mobile différentiel

Simulateur de Navigation Autonome par Asservissement Visuel (IBVS).

Ce projet simule un robot mobile à roues différentielles qui rejoint une position en se guidant sur l'image de sa caméra. La commande compare les quatre coins de la cible vus par la caméra à leur position désirée dans l'image, puis calcule les vitesses du robot et de la platine qui annulent cet écart.

### Fonctionnalités

- **Commande IBVS** à 3 degrés de liberté : vitesse linéaire du robot, rotation du robot et rotation de la platine
- **Évitement d'obstacles** par champ de potentiel répulsif, la platine compensant la rotation du robot pour garder la cible en vue
- **Recherche de la cible** par rotation de la caméra lorsqu'elle sort du champ de vision
- **Caméra virtuelle** (modèle sténopé) avec bruit gaussien réglable sur les points détectés
- **Modes manuel et automatique**, avec choix de la position de départ et des obstacles
- **Export des courbes** : erreurs visuelles, commandes de vitesse, trajectoires dans l'image et dans le plan

### Lancer le simulateur

```bash
pip install numpy opencv-python pygame matplotlib
python simu.py
```

---

## 📄 Documentation Officielle
Vous pouvez consulter ou télécharger le guide d'utilisation complet au format PDF ici :
👉 **[Télécharger le Guide d'Utilisation (PDF)](./Guide_Utilisation_IBVS.pdf)**

---

## 🎥 Démonstration du Simulateur
![Aperçu du Simulateur](./demo.gif)
