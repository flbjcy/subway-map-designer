# Architecture diagram

The blog embeds a vector flowchart generated from [architecture.mmd](architecture.mmd) with Mermaid 12.4.0 and the ELK layout engine. [architecture.config.json](architecture.config.json) specifies typography, spacing and routing. The rendered [architecture.svg](architecture.svg) is embedded inline; the published page does not need to load Mermaid.

Edit the Mermaid source to change the graph, then regenerate the SVG with the same renderer and configuration. Box geometry and connector routing come from the diagram engine. Do not reposition arrows through page CSS.

![Architecture](architecture.svg)

[Mermaid documentation](https://mermaid.js.org/config/usage.html)
