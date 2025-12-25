import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import java.io.File;

public class SalesTrainer {
    public static void main(String[] args) throws Exception {
        MultiLayerNetwork model = new MultiLayerNetwork(SalesNetworkConfig.getConfig());
        model.init();

        INDArray input = Nd4j.create(new double[][]{
                {0.1, 0, 0, 0, 0},
                {0.2, 0, 1, 1, 0},
                {0.5, 1, 0, 1, 1},
                {0.6, 0, 0, 0, 1},
                {0.7, 0, 1, 1, 0},
                {0.3, 0, 0, 1, 0},
                {0.4, 0, 0, 0, 0}
        });

        INDArray labels = Nd4j.create(new double[][]{
                {0.10}, {0.35}, {0.95}, {0.55}, {0.85}, {0.20}, {0.15}
        });

        DataSet ds = new DataSet(input, labels);
        for(int i = 0; i < 1500; i++) model.fit(ds);

        model.save(new File("sales_model.zip"), true);
        System.out.println("Модель обучена");
    }
}