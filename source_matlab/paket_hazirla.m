function kok = paket_hazirla()
% PAKET_HAZIRLA MATLAB'i bu v4 paketinin kok klasorune alir.
kok = fileparts(mfilename('fullpath'));
cd(kok);
addpath(kok);
paket_kontrol();
fprintf('Paket klasoru hazir: %s\n',kok);
end
