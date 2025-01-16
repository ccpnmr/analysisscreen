#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2024"
__credits__ = ("Ed Brooksbank, Morgan Hayward, Victoria A Higman, Luca Mureddu, Eliza Płoskoń",
               "Timothy J Ragan, Brian O Smith, Daniel Thompson",
               "Gary S Thompson & Geerten W Vuister")
__licence__ = ("CCPN licence. See https://ccpn.ac.uk/software/licensing/")
__reference__ = ("Skinner, S.P., Fogh, R.H., Boucher, W., Ragan, T.J., Mureddu, L.G., & Vuister, G.W.",
                 "CcpNmr AnalysisAssign: a flexible platform for integrated NMR analysis",
                 "J.Biomol.Nmr (2016), 66, 111-124, https://doi.org/10.1007/s10858-016-0060-y")
#=========================================================================================
# Last code modification
#=========================================================================================
__modifiedBy__ = "$modifiedBy: Luca Mureddu $"
__dateModified__ = "$dateModified: 2024-12-13 20:47:44 +0000 (Fri, December 13, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2017-05-28 10:28:42 +0000 (Sun, May 28, 2017) $"
#=========================================================================================
# Start of code
#=========================================================================================


#### GUI IMPORTS
import time

import pandas as pd

import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingDataFrames as mdf
from ccpn.AnalysisScreen.gui.widgets import HitFinderWidgets as hw
from ccpn.ui.gui.widgets.PipelineWidgets import GuiPipe
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.widgets.PulldownList import PulldownList
from ccpn.ui.gui.widgets.LineEdit import LineEdit
from ccpn.ui.gui.widgets.CheckBox import CheckBox
from ccpn.pipes.lib.Scale1Dspectra import getAutoScalingFactor1D

#### NON GUI IMPORTS
import numpy as np
import datetime
from tqdm import tqdm
from pprint import pformat
from ccpn.util.Logging import getLogger
from ccpn.framework.lib.pipeline.PipeBase import SpectraPipe, PIPE_SCREEN
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingAlgorithms import NearestMatch,\
    MatchingAlgorithmsNames, MatchingAlgorithmsDict
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.HitAnalysisLib as hLib
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
from collections import defaultdict
from ccpn.AnalysisScreen.lib.experimentAnalysis.Common import SampleReferenceSingletons

########################################################################################################################
###   Attributes:
###   Used in setting the dictionary keys on _kwargs either in GuiPipe and Pipe
########################################################################################################################


PipeName = 'Setup Screening dataset'
ReferenceSpectrumGroup = 'Reference_SpectrumGroup'
ControlSpectrumGroup = 'Control_SpectrumGroup'
DisplacerSpectrumGroup = 'Displacer_SpectrumGroup'
TargetSpectrumGroup = 'Target_SpectrumGroup'
SGVarNames = [ReferenceSpectrumGroup, ControlSpectrumGroup, TargetSpectrumGroup, DisplacerSpectrumGroup]
PeakListIndice = 'PeakList_Indice'
MatchingLabel = 'Matching_Engine'
RunName = 'Run_Name'
DefaultMatching = NearestMatch.name
DefaultPeakListIndice = -1
PeakProperty = 'Property'
Height = 'Height'
LW = 'LineWidths (experimental)'
Volume = 'Volume (experimental)'
PeakProperties = [Height, LW, Volume]
DefaultPeakProperty = Height

AvailableExpTypes = mv.MatchTrainingSet4Exp

## Widget variables and/or _kwargs keys
ReferenceSpectrumGroup = 'Reference_SpectrumGroup'
Control_SpectrumGroup = 'Control_SpectrumGroup'
Target_SpectrumGroup = 'Target_SpectrumGroup'
RefsFromSU = 'Use_Substance_referenceSpectra'
TrainingClassifierExpType = 'Experiment_Type' #used for grabbing the training dataset for scoring the matches

InitialMatchingTolerance = 'Initial_matching_tolerance(ppm)'
MatchingStep = 'Increasing_matching_step(ppm)'
FinalMatchingTolerance = 'Final_matching_tolerance(ppm)'
ReferencePeakListIndex = 'Reference_PeakList'
TargetPeakListIndex = 'Target_PeakList'
DefaultRunName = 'RunName' #this will be over written with a timestamp as default name
DefaultTrainingClassifierExpType = mv.F
IncludeUnmatchedSubstances = 'Include_Unmatched_Substances'
AutoScaleControlSpectra = 'AutoScale_Control-Target_Spectra'

## defaults

DefaultReferencePeakListIndex = -1
DefaultTargetPeakListIndex = -1
DefaultInitialTolerance = 0.01
DefaultMatchingStep = 0.01
DefaultFinalTolerance = 1
DefaultMatchTargetOnlyOnce=False
DefaultRefsFromSU=False
DefaultMatchingEngine = 'ClosestChemicalShift'
DefaultIncludeUnmatchedSubstances = False
DefaultAutoScaleControlSpectra = False

########################################################################################################################
##########################################      ALGORITHM       ########################################################
########################################################################################################################




# from ccpn.util.decorators import profile
# @profile('/Users/luca/Documents/V3-testings/profiling/')
def _createMatchDF(pipe, referencesSpectrumGroup, controlSpectrumGroup, targetSpectrumGroup, displacerSpectrumGroup=None,
                   matchingEngine=NearestMatch, useSUreferenceSpectra=False, trainingClassifierType=mv.F,
                   addUnmatchedReferences=True, addUnmatchedToReference=True, excludeBelowFigureOfMerit=0,
                   autoScale=False, rawDataDict=None,   pipeIndex=0,
                   **kwargs):
    """
    See more at AnalysisScreen.lib.experimentAnalysis.matching.MatchesObjects
    :param referencesSpectrumGroup:
    :param controlSpectrumGroup:
    :param targetSpectrumGroup:
    :param displacerSpectrumGroup:
    :param matchingEngine:
    :param useSUreferenceSpectra:
    :param trainingClassifierType:
    :param excludeBelowFigureOfMerit don't match peaks if their figure of merit is below this threshold
    :param kwargs:
    :return: dataframe
    """
    project = controlSpectrumGroup.project
    peakMatches1D = mdf.PeakMatches1D()

    matchingClassifier = hLib._getMatchingScoreClassifier(trainingClassifierType=trainingClassifierType)
    getLogger().info('Matching spectral peaks')

    if useSUreferenceSpectra: ## gets references spectra from the link sample-component-substance-referenceSpectra
        referencesSpectra = [None]*len(controlSpectrumGroup.spectra)
    else:
        if not referencesSpectrumGroup:
            getLogger().error('References SpectrumGroup not given')
            referencesSpectra = [None] * len(controlSpectrumGroup.spectra)
        else:
            referencesSpectra = referencesSpectrumGroup.spectra

    if not displacerSpectrumGroup: ## gets references spectra from the link sample-component-substance-referenceSpectra
        displacerSpectra = [None]*len(controlSpectrumGroup.spectra)
    else:
        displacerSpectra = displacerSpectrumGroup.spectra

    scalingFactors = []
    dDict =  defaultdict(list)
    unmatchedTargetControlPeaks = []
    unmatchedReferencePeaks = []
    totalSteps = len(targetSpectrumGroup.spectra) + 1#final step after the loop
    # with tqdm(total=totalSteps, desc="Processing", unit="step"):
    if True:
        for referenceSpectrum, controlSpectrum, targetSpectrum, displacerSpectrum in zip(
                                                                                    referencesSpectra,
                                                                                    controlSpectrumGroup.spectra,
                                                                                    targetSpectrumGroup.spectra,
                                                                                    displacerSpectra) :
            #get the noiseLevel
            if not pipe.pipeline.isRunning:
                raise RuntimeError('Pipeline stopped by the user')

            controlPeakList = controlSpectrum.peakLists[DefaultPeakListIndice]
            targetPeakList = targetSpectrum.peakLists[DefaultPeakListIndice]
            if not len(controlPeakList.peaks) == len(targetPeakList.peaks):
                # Deal with a mismatch, although it can lead to ambiguity.
                getLogger().error('%s: Peak count mismatched between peakLists: %s,%s. '
                                    'Make sure the two peakLists have the same number of comparable peaks. Skipped.'
                    % (PipeName, controlPeakList.pid, targetPeakList.pid))
                continue
            if useSUreferenceSpectra:
                sampleReferenceSingletons = SampleReferenceSingletons()
                references = sampleReferenceSingletons.get(targetSpectrum.sample.pid)
            else:
                references = [referenceSpectrum]
            if len(references) == 0:
                getLogger().warning('No references found for %s. Nothing to match' % str(targetSpectrum.pid))

            ## do the scaling first if requested.
            if autoScale:
                scalingFactor = getAutoScalingFactor1D(controlSpectrum, targetSpectrum)
                targetSpectrum.scale *= scalingFactor
                scalingFactors.append(scalingFactor)

            referencePeaks = [peak for reference in references for peak in reference.peakLists[DefaultPeakListIndice].peaks]
            targetPeaks = targetSpectrum.peakLists[DefaultPeakListIndice].peaks
            controlPeaks = controlSpectrum.peakLists[DefaultPeakListIndice].peaks
            if displacerSpectrum:
                displacerPeaks = displacerSpectrum.peakLists[DefaultPeakListIndice].peaks
            else:
                displacerPeaks = [None]*len(controlPeaks)
            ## do the actual match and fill dataframe
            groupPeaks = [referencePeaks, controlPeaks, targetPeaks, displacerPeaks]
            matchedReferencePeaks, matchedTargetPeaks, dd = hLib._getMatchedReferenceAndTargetPeaks(
                                                                    *groupPeaks,
                                                                    matchingClassifier,
                                                                    matchingEngine=matchingEngine,
                                                                    )
            dDict = hLib.mergeDefaultDicts(dDict, dd)
            ## add unmatched References peaks on dataset but only if Figure of Merit is > 0
            unmatchedReferencePeaks += [p for p in referencePeaks if p not in matchedReferencePeaks]
            ## add unmatched Target-Control peaks on dataset, even if are not assigned to any peak. (Requested)
            for controlPeak, targetPeak in zip(controlPeaks, targetPeaks):
                if targetPeak not in (list(set(matchedTargetPeaks))):
                    unmatchedTargetControlPeaks.append((controlPeak, targetPeak))

        df = pd.DataFrame(dDict)
        peakMatches1D[df.columns] = df.values
        ## now check and add missing substances in the dataset. For example because the reference spectra did not have peaks.
        if useSUreferenceSpectra:
            sampleReferenceSingletons = SampleReferenceSingletons()
            getLogger().info('Searching for unmatched reference spectra/substances')
            hLib._addUnmatchedSubstancesToDataFrame(peakMatches1D, controlSpectrumGroup.spectra,
                                                    targetSpectrumGroup.spectra, displacerSpectra,  sampleReferenceSingletons=sampleReferenceSingletons)

        ## remove scores for Matches if flagged EXCLUDED
        peakMatches1D[mv.SpectrumHit_PeakScore] = np.where(peakMatches1D[mv.Reference_Flag_Label] == mv.EXCLUDED,
                                                           np.nan, ## set to nan if condition
                                                           peakMatches1D[mv.SpectrumHit_PeakScore]) ## else keep current

        ## add the unmacthed
        for peaks in unmatchedTargetControlPeaks:
            controlPeak, targetPeak = peaks
            hLib._fillPartiallyPeakMatches1D(peakMatches1D, controlPeak, targetPeak)
        for refPeak in unmatchedReferencePeaks:
            i = hLib._getUniqueID()
            hLib._fillCommonPeakProperies_(peakMatches1D, i, mv.Reference_, refPeak)

        peakMatches1D._applyID()
        peakMatches1D.set_index(mv._ID, drop=False, inplace=True)
        peakMatches1D[mv._IsPlaceHolder] = False
        # add Matching scores
        conditionData = hLib._getMatchingConditionsData()
        getLogger().info('Recalculating Matching Scores...')
        peakMatches1D = hLib._recalculateMatchingScoresData(project, peakMatches1D, conditionData, intraLimits=[0.005], rawDataDict=rawDataDict)
    return peakMatches1D


############################################################
######################     GUI PIPE    ##########################
############################################################


class SetupScreeningDatasetGuiPipe(GuiPipe):
    pipeName = PipeName

    def __init__(self, name=pipeName, parent=None, project=None, **kw):
        super(SetupScreeningDatasetGuiPipe, self)
        GuiPipe.__init__(self, parent=parent, name=name, project=project, **kw)
        self.parent = parent

        date = datetime.datetime.now().strftime("%y-%m-%d-%H-%M")
        runName = self.parent.pipelineName + '_' + date

        row = 0
        Label(self.pipeFrame, RunName, grid=(row, 0))
        setattr(self, RunName, LineEdit(self.pipeFrame, text=runName, grid=(row, 1)))
        row += 1

        hw._addSGpulldowns(self, row, SGVarNames)
        row += len(SGVarNames)

        Label(self.pipeFrame, MatchingLabel, grid=(row, 0))
        setattr(self, MatchingLabel, PulldownList(self.pipeFrame, texts=MatchingAlgorithmsNames, grid=(row, 1)))
        row += 1

        Label(self.pipeFrame, TrainingClassifierExpType, grid=(row, 0))
        setattr(self, TrainingClassifierExpType, PulldownList(self.pipeFrame, texts=AvailableExpTypes, grid=(row, 1)))
        row += 1

        tipText = 'Tick if not providing a Reference SpectrumGroup with reference Mixtures. '
        Label(self.pipeFrame, RefsFromSU, tipText=tipText, grid=(row, 0))
        setattr(self, RefsFromSU, CheckBox(self.pipeFrame, checked=DefaultRefsFromSU,
                                           tipText=tipText, grid=(row, 1)))
        row += 1
        tipText = '''Scale spectra in a way  to have the Control-Spectrum (e.g. without a protein-target) with higher intensities than a Target-Spectrum (recorded with a protein-target). '''
        Label(self.pipeFrame, AutoScaleControlSpectra, tipText=tipText, grid=(row, 0))
        setattr(self, AutoScaleControlSpectra, CheckBox(self.pipeFrame, checked=DefaultAutoScaleControlSpectra,
                                           tipText=tipText, grid=(row, 1)))
        row += 1

        self._updateWidgets()

    def _updateWidgets(self):
        self._setSpectrumGroupPullDowns(SGVarNames, headerText='None', headerEnabled=True, )



########################################################################################################################
##########################################       PIPE      #############################################################
########################################################################################################################


class  SetupScreeningDatasetPipe(SpectraPipe):
    """
    Apply  phasing to all the spectra in the pipeline
    """

    guiPipe = SetupScreeningDatasetGuiPipe
    pipeName = PipeName
    pipeCategory = PIPE_SCREEN

    _kwargs = {
                ReferenceSpectrumGroup: 'ReferenceSpectrumGroup.pid',
                ControlSpectrumGroup: 'ControlSpectrumGroup.pid',  # this will be replaced by the SG pid in the gui
                TargetSpectrumGroup: 'TargetSpectrumGroup.pid',
                DisplacerSpectrumGroup: 'DisplacerSpectrumGroup.pid',
                MatchingLabel: DefaultMatchingEngine,
                RefsFromSU: DefaultRefsFromSU,
                RunName: DefaultRunName,
                TrainingClassifierExpType: DefaultTrainingClassifierExpType,
                AutoScaleControlSpectra: DefaultAutoScaleControlSpectra,
                # TargetPeakListIndex:DefaultTargetPeakListIndex,
                # ReferencePeakListIndex:DefaultReferencePeakListIndex
                }


    def runPipe(self, spectra, **kwargs):
        """
        :param spectra: inputData
        :return: spectra
        # tbd: in theory this pipe should return a df or dataset
        """
        getLogger().info(pformat(self._kwargs, compact=True))
        pipeIndex = kwargs.get('pipeIndex')
        self.pipeline._set1DRawDataDict()  # we need to refresh the rawData as we shift the values
        referencesSpectrumGroup = self._getSpectrumGroup(self._kwargs[ReferenceSpectrumGroup])
        controlSpectrumGroup = self._getSpectrumGroup(self._kwargs[ControlSpectrumGroup])
        targetSpectrumGroup = self._getSpectrumGroup(self._kwargs[TargetSpectrumGroup])
        displacerSpectrumGroup = self._getSpectrumGroup(self._kwargs[DisplacerSpectrumGroup])
        groups = [referencesSpectrumGroup, controlSpectrumGroup, targetSpectrumGroup, displacerSpectrumGroup]
        matchingEngineName = self._kwargs[MatchingLabel]
        refsFromSU = self._kwargs[RefsFromSU]
        matchingEngine = MatchingAlgorithmsDict.get(matchingEngineName)
        runName =  self._kwargs[RunName]
        trainingClassifierType = self._kwargs[TrainingClassifierExpType]
        autoScale = self._kwargs[AutoScaleControlSpectra]
        rawDataDict = self.pipeline._rawDataDict

        groups = [referencesSpectrumGroup, controlSpectrumGroup, targetSpectrumGroup, displacerSpectrumGroup]
        _spectra = []
        for sg in groups:
            if sg is not None:
                _spectra.extend(sg.spectra)
        self.pipeline._updateTheNoiseSDBase(_spectra, rawDataDict)

        if runName is None or runName == '':
            runName = self.pipeline.pipelineName + '_' +  datetime.datetime.now().strftime("%y-%m-%d-%H-%M")

        if self.project is not None:
            if None not in [controlSpectrumGroup, targetSpectrumGroup]:
                peakMatches1D = _createMatchDF(self, *groups, matchingEngine=matchingEngine,
                                               useSUreferenceSpectra=refsFromSU,
                                               trainingClassifierType=trainingClassifierType,
                                               autoScale=autoScale, rawDataDict=rawDataDict,
                                               pipeIndex=pipeIndex
                                               )
                sgDict = hLib._getSGDict(*groups)
                dataTable =  hLib._newDTfromDF(peakMatches1D, self.project, runName, sgDict=sgDict)
                humanPipelineKwargs = self.pipeline._getRunPipesSettings()
                sgDataPaths = self._getDirSpectrumGroupsDataPaths(groups)
                dataTable.setMetadata(mv._HitAnalysisSourcePipeline, humanPipelineKwargs)
                dataTable.setMetadata(mv.SGDataPaths, sgDataPaths)

                return spectra
            else:
                getLogger().warning('Impossible to run Screening Matching without the Control or Target SpectrumGroup')

    @staticmethod
    def _getDirSpectrumGroupsDataPaths(spectrumGroups):
        """_internal. Get the spectrumGroups spectra unique directory paths. Used for the pipeline settings (report)"""
        from ccpn.util.Path import aPath
        data = {}
        for sg in spectrumGroups:
            dd = set()
            if sg is not None:
                for sp in sg.spectra:
                    pa = aPath(sp.filePath)
                    if pa:
                        dd.add(str(pa.parent))
                data[sg.name] = list(dd)
        return data


SetupScreeningDatasetPipe.register()  # Registers the pipe in the pipeline
