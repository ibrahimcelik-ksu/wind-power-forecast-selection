function figures_matlab()
% Redraw Figs. 6–9. Run in MATLAB with figure_data.csv beside this function.
root = fileparts(mfilename('fullpath'));
D = readtable(fullfile(root,'figure_data.csv'),'TextType','string');
farms = ["Penmanshiel","Kelmarsh","HillofTowie"];
names = ["Penmanshiel","Kelmarsh","Hill of Towie"];
models = ["Linear","LightGBM","GRU","Transformer"];
colors = [.08 .34 .46; .70 .32 .13; .33 .44 .28; .51 .28 .53];
marks = {'o','s','^','d'}; styles = {'-','--','-.',':'};
for num=6:9
    f=figure('Color','white','Units','inches','Position',[1 1 8 3.1]);
    panels=3-(num==9); tiles=tiledlayout(f,1,panels,'TileSpacing','compact','Padding','compact');
    df=D(D.figure==num,:);
    for j=1:panels
        ax=nexttile(tiles);hold(ax,'on');
        g=df(df.farm==farms(j),:);title(ax,names(j));ax.FontSize=8;
        if num<8
            yline(ax,0,'HandleVisibility','off','Color',[.5 .5 .5]);
            for i=1:4
                m=models(i);p="fixed-continuous";label=m;
                if num==7
                    mm=["GRU","Transformer"];pp=["fixed-persistence","fixed-continuous"];
                    m=mm(ceil(i/2));p=pp(1+mod(i-1,2));label=m+" "+p;
                end
                a=sortrows(g(g.model==m & g.policy==p,:),'x');
                plot(ax,a.x,a.delta_kW,'Marker',marks{i},'LineStyle',styles{i},'Color',colors(i,:), ...
                    'MarkerSize',4,'DisplayName',label);
            end
            if num==6
                xlabel(ax,'Forecast lead (min)');xticks(ax,10:10:60);
            else
                xlabel(ax,'Test year');
            end
            if j==1,ylabel(ax,'Fixed rule minus reference MAE (kW)');end
        elseif num==8
            xline(ax,0,'HandleVisibility','off');
            ps=["c0595","c1090","c2080"];labels=["5–95%","10–90%","20–80%"];
            for i=1:3
                a=g(g.policy==ps(i),:);[~,id]=ismember(a.model,models);
                bars(ax,a,5-id+.18*(2-i),colors(i,:),marks{i},labels(i));
            end
            yticks(ax,1:4);yticklabels(ax,fliplr(models));ylim(ax,[.4,4.6]);xlabel(ax,'Curve minus continuous MAE (kW)');
        else
            xline(ax,0,'HandleVisibility','off');
            panels8=["annual","quarter"];titles=["Annual folds: farm-day","2016 Q4: turbine-day"];title(ax,titles(j));
            for i=1:4
                a=df(df.policy==panels8(j) & df.model==models(i),:);
                if isempty(a),continue,end
                [~,id]=ismember(a.farm,farms);bars(ax,a,4-id+.16*(2.5-i),colors(i,:),marks{i},models(i));
            end
            yticks(ax,1:3);yticklabels(ax,fliplr(names));ylim(ax,[.4,3.6]);xlabel(ax,'Curve minus equal-count MAE (kW)');
        end
        if j==1
            lg=legend(ax,'Orientation','horizontal','Box','off','FontSize',8);lg.Layout.Tile='north';
        end
    end
    name=fullfile(root,sprintf('Fig%d',num));savefig(f,[name '.fig']);
    exportgraphics(f,[name '.png'],'Resolution',600);exportgraphics(f,[name '.pdf'],'ContentType','vector');
end
end
function bars(ax,a,y,c,m,label)
    errorbar(ax,a.delta_kW,y,a.delta_kW-a.lo95,a.hi95-a.delta_kW,'horizontal', ...
        'LineStyle','none','Marker',m,'Color',c,'CapSize',4,'DisplayName',label);
end
