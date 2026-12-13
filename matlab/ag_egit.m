function [val,testTah]=ag_egit(X,Y,temel,egitim,dog,test,ad)
% Denklem (2)–(8) ve (11)–(13). Girdiler en eskiden en yeniye dizilir.
X=single(X); Y=single(Y);
val=zeros(numel(dog),6); testTah=zeros(numel(test),6);
bilstm=startsWith(ad,"BiLSTM"); mutlak=endsWith(ad,"MAE");
for seed=[17,41,73]
    rng(seed,'twister');
    if bilstm
        h=6; par.w=agirlik(4+h,4*h); par.b=dlarray(single([zeros(h,1);ones(h,1);zeros(2*h,1)]));
        par.wr=agirlik(4+h,4*h); par.br=par.b;
        cikis=2*h;
    else
        h=8; par.w=agirlik(4+h,2*h); par.b=dlarray(zeros(2*h,1,'single'));
        par.wc=agirlik(4+h,h); par.bc=dlarray(zeros(h,1,'single')); cikis=h;
    end
    par.wo=dlarray(0.02*randn(6,cikis,'single')); par.bo=dlarray(zeros(6,1,'single'));
    m=[]; v=[]; iter=0; eniyi=Inf;
    rng(43,'twister');
    for epoch=1:10
        sirali=egitim(randperm(numel(egitim)));
        for j=1:192:numel(sirali)
            id=sirali(j:min(j+191,end)); iter=iter+1;
            grad=dlfeval(@turev,par,X(id,:),Y(id,:),bilstm,mutlak);
            [par,m,v]=adamupdate(par,grad,m,v,iter,0.002);
        end
        hata=cikar(par,X(dog,:),bilstm)-Y(dog,:);
        if mutlak, kayip=mean(abs(hata),'all'); else, kayip=mean(hata.^2,'all'); end
        if kayip<eniyi, eniyi=kayip; eniyiPar=par; end
    end
    val=val+max(0,min(1.05,temel(dog)+double(cikar(eniyiPar,X(dog,:),bilstm))))/3;
    testTah=testTah+max(0,min(1.05,temel(test)+double(cikar(eniyiPar,X(test,:),bilstm))))/3;
end
end
function w=agirlik(giris,cikis)
w=dlarray(randn(cikis,giris,'single')/sqrt(giris));
end
function grad=turev(par,x,y,bilstm,mutlak)
e=ileri(par,x,bilstm)-y';
if mutlak, L=mean(abs(e),'all'); else, L=mean(e.^2,'all'); end
grad=dlgradient(L,par);
end
function y=cikar(par,x,bilstm)
y=zeros(size(x,1),6,'single');
for j=1:512:size(x,1)
    id=j:min(j+511,size(x,1));
    y(id,:)=extractdata(ileri(par,x(id,:),bilstm))';
end
end
function y=ileri(p,x,bilstm)
if bilstm
    a=yon(x,p.w,p.b,1:24,true);
    b=yon(x,p.wr,p.br,24:-1:1,true);
    son=[a;b];
else
    son=yon(x,p.w,p.b,1:24,false,p.wc,p.bc);
end
y=p.wo*son+p.bo;
end
function s=yon(x,w,b,sira,lstm,wc,bc)
if lstm, h=6; else, h=8; end
n=size(x,1); s=dlarray(zeros(h,n,'single')); c=s; bos=zeros(2,n,'single');
for j=sira
    a=[x(:,2*j-1:2*j)';bos];
    g=w*[a;s]+b;
    if lstm
        i=sigmoid(g(1:h,:)); f=sigmoid(g(h+1:2*h,:)); o=sigmoid(g(2*h+1:3*h,:));
        c=f.*c+i.*tanh(g(3*h+1:end,:)); s=o.*tanh(c);
    else
        z=sigmoid(g(1:h,:)); r=sigmoid(g(h+1:end,:));
        aday=tanh(wc*[a;r.*s]+bc); s=z.*s+(1-z).*aday;
    end
end
end
