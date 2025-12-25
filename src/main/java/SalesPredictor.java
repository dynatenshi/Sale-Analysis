import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import java.io.File;

public class SalesPredictor {
    public static void main(String[] args) throws Exception {
        File modelFile = new File("sales_model.zip");
        if (!modelFile.exists()) return;
        MultiLayerNetwork model = MultiLayerNetwork.load(modelFile, true);

        double[][] scenarios = {
                {0.1, 0, 0, 0, 0}, // Понедельник, дефолт
                {0.1, 0, 0, 1, 1}, // Понедельник + Солнце + Зарплата
                {0.5, 0, 1, 0, 0}, // Пятница + Скидка
                {0.7, 0, 1, 1, 0}, // Воскресенье + Скидка + Солнце
                {0.3, 1, 0, 0, 0}, // Среда + Праздник
                {0.6, 1, 1, 1, 1}  // Суббота + Праздник + Скидка + Солнце + Зарплата
        };

        String[] descriptions = {
                "Мрачный понедельник",
                "Понедельник (ЗП + Солнце)",
                "Пятничная распродажа",
                "Солнечный выходной со скидкой",
                "Праздничная среда",
                "Счастливая суббота"
        };

        System.out.println("=== СРАВНИТЕЛЬНЫЙ АНАЛИЗ ПРОГНОЗОВ ===");
        for (int i = 0; i < scenarios.length; i++) {
            INDArray input = Nd4j.create(new double[][]{scenarios[i]});
            double prediction = model.output(input).getDouble(0) * 100;
            System.out.printf("%-30s -> Прогноз: %.2f ед.%n", descriptions[i], prediction);
        }
    }
}