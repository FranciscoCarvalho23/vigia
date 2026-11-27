# Guia para apresentar o Vigia em entrevistas

## Pitch de 30 segundos

> "Construí um sistema de análise de vídeo que transforma uma câmara fixa em dados estruturados. Usa YOLO11 para detetar objetos e ByteTrack para seguir cada um entre frames. Por cima disso implementei a camada de analytics: contagem direcional em linhas, ocupação e tempo de permanência em zonas, velocidade real com calibração por homografia e mapas de calor. Tem dashboard em Streamlit, CLI, 42 testes e CI. Validei as contagens contra contagens manuais: 8/8 carros e 7/7 pessoas."

## Demo ao vivo (3 minutos)

1. `streamlit run app/streamlit_app.py`
2. Escolhe **Traffic** e mostra a linha de contagem (a seta indica o sentido "in") e o quadrilátero verde de calibração.
3. Separador **Run**, com *Max seconds* = 15: mostra IDs, trajetórias, km/h e o log de eventos em tempo real.
4. Separador **Results**: KPIs, gráfico cumulativo de passagens, mapa de calor, tabela de tracks e download do CSV.
5. Muda para **Pedestrians**, edita a zona na tabela e mostra que o preview atualiza logo.

## Perguntas prováveis e respostas

**Qual a diferença entre deteção e tracking?**
A deteção é por frame e não tem memória. O tracking associa as deteções entre frames e atribui um ID estável. O ByteTrack faz a associação com IoU e filtro de Kalman, e o truque dele é usar também as deteções de baixa confiança numa segunda ronda, o que recupera objetos parcialmente ocultos.

**Como evitas contar a mesma pessoa duas vezes na linha?**
Com três mecanismos:
- **Banda morta (histerese):** dentro de ±4 px da linha, o lado do objeto não muda.
- **Teste de interseção com o segmento:** o movimento tem de cruzar o segmento desenhado, não a reta infinita.
- **Memória por ID:** o lado de cada objeto é guardado por ID e esquecido quando o track expira.

**Porque é que usas homografia para a velocidade?**
Com perspetiva, um pixel ao fundo da imagem corresponde a mais metros do que um pixel perto da câmara. A homografia projeta os pontos no plano do chão em metros. Além disso:
- A velocidade é medida numa janela de 1 s, para atenuar o ruído das caixas.
- Só é calculada dentro da área calibrada, porque fora dela a transformação extrapola.

**Como validaste?**
- **Trânsito e sala:** contei à mão frame a frame e transformei essas contagens em testes de regressão (`tests/test_ground_truth.py`).
- **Peões:** inspecionei visualmente cada uma das 19 passagens, antes e depois. Isto mede precisão, não recall.
- Sei que o recall é a parte fraca nas cenas com oclusões.

**Como testas sem correr o modelo?**
O pipeline depende de um protocolo `Tracker`. Nos testes, um `FakeTracker` reproduz trajetórias guionadas, o que dá testes determinísticos e rápidos (40 testes em menos de 1 s) e CI sem GPU nem download de pesos.

**Quais são as limitações?**
- Trocas de ID com oclusões fortes.
- A calibração de velocidade da demo é aproximada.
- O desempenho em CPU com modelos maiores fica abaixo do tempo real.

**O que farias a seguir?**
- Re-identificação (ReID).
- Exportar para ONNX/OpenVINO.
- Streams RTSP com fila de frames.
- Guardar eventos numa base de dados.
- Fine-tuning num dataset próprio.

**Porque o YOLO11n?**
É o melhor compromisso para CPU: cerca de 80 ms por frame, contra 180 ms do `s`. O `s` encontra mais pessoas pequenas (24 tracks contra 16), e a escolha depende do hardware e do tamanho dos objetos na cena.

## Conceitos a rever antes

- IoU, NMS, mAP, precision/recall.
- Filtro de Kalman e algoritmo húngaro (associação no tracking).
- Homografia e `cv2.getPerspectiveTransform`.
- Point-in-polygon (ray casting) e produto vetorial para saber o lado de uma linha.
