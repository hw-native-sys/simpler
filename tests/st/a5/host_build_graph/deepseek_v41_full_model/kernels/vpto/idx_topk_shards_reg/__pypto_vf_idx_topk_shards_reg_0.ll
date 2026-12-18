; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vnot.x.v64i32(<64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16>, <128 x i16>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32>, i32)

declare <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16>, i32)

declare <256 x i1> @llvm.hivm.ppack.z(<256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_idx_topk_shards_reg_0(ptr addrspace(6) %0, i32 %1, i32 %2) #0 {
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 25600
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 76800
  %6 = getelementptr i16, ptr addrspace(6) %0, i64 77312
  br label %7

7:                                                ; preds = %aivscope.latch, %3
  %8 = phi i64 [ %61, %aivscope.latch ], [ 0, %3 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %62

10:                                               ; preds = %7
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %12 = sext i32 %1 to i64
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %14 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 64)
  %15 = extractvalue { <256 x i1>, i32 } %14, 0
  %16 = extractvalue { <256 x i1>, i32 } %14, 1
  %17 = call <256 x i1> @llvm.hivm.pset.b8(i32 8)
  %18 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 32768, <256 x i1> %11, i32 1)
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 65535, <256 x i1> %11, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 127, <256 x i1> %11, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %2, <256 x i1> %11, i32 1)
  %22 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  br label %23

23:                                               ; preds = %26, %10
  %24 = phi i64 [ %59, %26 ], [ 0, %10 ]
  %25 = icmp slt i64 %24, %12
  br i1 %25, label %26, label %60

26:                                               ; preds = %23
  %27 = mul i64 %24, 64
  %28 = mul i64 %27, 2
  %29 = getelementptr i8, ptr addrspace(6) %4, i64 %28
  %30 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %29, i32 0, i32 14, i32 0)
  %31 = trunc i64 %27 to i32
  %32 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %31, i32 0)
  %33 = bitcast <128 x i16> %30 to <64 x i32>
  %34 = call <64 x i32> @llvm.hivm.vnot.x.v64i32(<64 x i32> %33, <256 x i1> %11)
  %35 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %33, <64 x i32> %18, <256 x i1> %11)
  %36 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %34, <64 x i32> %19, <256 x i1> %11)
  %37 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v64i32(<64 x i32> %33, <64 x i32> %18, <256 x i1> %11)
  %38 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %36, <64 x i32> %35, <256 x i1> %37)
  %39 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %32, <64 x i32> %21, <256 x i1> %11)
  %40 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %38, <64 x i32> %20, <256 x i1> %39)
  %41 = bitcast <64 x i32> %40 to <128 x i16>
  %42 = call { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16> %41, <128 x i16> %41)
  %43 = extractvalue { <128 x i16>, <128 x i16> } %42, 0
  %44 = extractvalue { <128 x i16>, <128 x i16> } %42, 1
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %43, ptr addrspace(6) %5, i32 0, i32 1, i32 0, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vst.vld()
  %45 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %40, i16 8, <256 x i1> %11)
  %46 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %5, i32 0, i32 0, i32 0)
  %47 = bitcast <64 x i32> %45 to <256 x i8>
  %48 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %45, i32 0)
  %49 = mul i64 %27, 2
  %50 = getelementptr i8, ptr addrspace(6) %0, i64 %49
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %46, ptr addrspace(6) %50, i32 0, i32 1, i32 0, <256 x i1> %15)
  %51 = call <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16> %48, i32 0)
  call void @llvm.hivm.mem.bar.vst.vld()
  %52 = call <256 x i1> @llvm.hivm.ppack.z(<256 x i1> %39, i32 0)
  %53 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %6, i32 0, i32 0, i32 0)
  %54 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %6, i32 256, i32 0, i32 0)
  %55 = call <256 x i1> @llvm.hivm.ppack.z(<256 x i1> %52, i32 0)
  %56 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %55, <256 x i1> %17, <256 x i1> %22)
  %57 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %53, <256 x i8> %51, <256 x i1> %56, i32 0)
  %58 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %54, <256 x i8> %51, <256 x i1> %56, i32 1)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %57, ptr addrspace(6) %6, i32 0, i32 1, i32 0, <256 x i1> %13)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %58, ptr addrspace(6) %6, i32 256, i32 1, i32 0, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vv.all()
  %59 = add i64 %24, 1
  br label %23

60:                                               ; preds = %23
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %60
  %61 = add i64 %8, 1
  br label %7, !llvm.loop !1

62:                                               ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
