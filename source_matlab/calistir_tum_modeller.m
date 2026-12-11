function T = calistir_tum_modeller(dosya)
% CALISTIR_TUM_MODELLER Kaynak sahadaki tum makale modellerini yeniden egitir.
% UYARI: LightGBM modelleri icin MATLAB Python arayuzunde lightgbm + scipy gerekir.
arguments
    dosya (1,1) string = ""
end
paket_hazirla();
dosya = veri_dosyasi_bul(dosya);
veri_dogrula(dosya);
transformer_kontrol;
% Sentetik smoke testi Deep Learning Toolbox gerektirir.
transformer_egitim_kontrol;
% LightGBM baslamadan once Python ve paketleri acikca dogrula.
python_kontrol(true);
modeller = ["Ridge","LAD","LightGBM-MSE","LightGBM-MAE", ...
            "GRU-MSE","GRU-MAE","BiLSTM-MSE", ...
            "Transformer-MSE","Transformer-MAE"];
T = kaynak_deneyi(dosya,modeller);
writetable(T,fullfile(fileparts(mfilename('fullpath')),'kaynak_sonuclari_dogrulanmis.csv'));
fprintf('\n60 dakika / surekli model kullanimi:\n');
disp(T(T.Ufuk_dk==60 & T.Kural=="Sürekli",:));
end
